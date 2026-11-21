"""
Inference-only logit cache for the revision analyses (no training).

One pass over the slice tables feeds many checkpoints at once, so each slice is
read from disk only once per split. Slices are read as raw HU, and the HU
window and any resizing are applied on the GPU per configuration, exactly as
`PEDataset` does (window first, then bilinear resize). All inference is float32.

Writes OUTPUT/analiz_cache/cache/logits_<experiment>_<split>.npz
(logits, nifti_slice_idx, label, study), same layout as `cached_logits`.

usage: python analysis_s1_logits.py [--groups masked dicom crop] [--batch 32]
"""
import os, sys, argparse, time
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # pe_benchmark_pipeline.py
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pe_benchmark_pipeline as pbp

BASE = os.environ.get("PE_BASE_DIR", os.getcwd())   # folder that contains OUTPUT/ (set PE_BASE_DIR or cd into it)
CACHE_ROOT = os.path.join(BASE, "OUTPUT", "analiz_cache")
pbp.P = pbp.Paths(BASE)
pbp.P.ckpt_dir = os.path.join(CACHE_ROOT, "checkpoints")
pbp.P.cache_dir = os.path.join(CACHE_ROOT, "cache")
os.makedirs(pbp.P.cache_dir, exist_ok=True)

MODELS = list(pbp.MODEL_REGISTRY)
DEF_HU = pbp.DEFAULT_HU
HU_WINDOWS = {"narrow_mediast": (-150, 350), "vascular_tight": (0, 500),
              "very_wide": (-200, 1000), "contrast_narrow": (100, 500)}


def cfgs(group):
    out = []
    if group == "masked":
        for m in MODELS:
            out.append(dict(exp=f"masked_clean_{m}", model=m, size=pbp.get_img_size(m, 512),
                            hu=DEF_HU, splits=("val", "test")))
        for s in (224, 320, 384):
            out.append(dict(exp=f"resolution_ablation_convnext_{s}", model="convnext_small",
                            size=s, hu=DEF_HU, splits=("val", "test")))
        for w, hu in HU_WINDOWS.items():
            out.append(dict(exp=f"hu_ablation_{w}_convnext", model="convnext_small",
                            size=512, hu=hu, splits=("val", "test")))
    elif group == "dicom":
        for m in MODELS:
            out.append(dict(exp=f"dicom_clean_{m}", model=m, size=pbp.get_img_size(m, 512),
                            hu=DEF_HU, splits=("val", "test")))
    elif group == "crop":
        for m in MODELS:
            out.append(dict(exp=f"masked_crop320_{m}", model=m, size=pbp.get_img_size(m, 320),
                            hu=DEF_HU, splits=("val", "test")))
    return out


class RawDS(Dataset):
    def __init__(self, df, npy_dir, native):
        self.df, self.nd, self.n = df.reset_index(drop=True), npy_dir, native
        self.study = self.df["StudyInstanceUID"].values
        self.z = self.df["nifti_slice_idx"].values.astype(int)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        s, z = self.study[i], int(self.z[i])
        ch = [pbp.read_npy_safe(self.nd, s, z + d, z, self.n) for d in (-1, 0, 1)]
        return torch.from_numpy(np.stack(ch))


def prep(x, hu, size):
    lo, hi = hu
    x = (x.clamp(lo, hi) - lo) / (hi - lo)
    if x.shape[-1] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    return torch.nan_to_num(x, nan=0.0)


def run_group(group, batch):
    ds_cfg = pbp.get_datasets()[{"masked": "masked_clean", "dicom": "dicom_clean",
                                  "crop": "masked_crop320"}[group]]
    df_all = pbp.load_split_df(ds_cfg)
    native = ds_cfg["native_size"]
    for split in ("val", "test"):
        todo = [c for c in cfgs(group) if split in c["splits"]
                and not os.path.exists(os.path.join(pbp.P.cache_dir, f"logits_{c['exp']}_{split}.npz"))]
        if not todo:
            continue
        df = df_all[df_all["split"] == split].reset_index(drop=True)
        print(f"[{group}/{split}] {len(df)} slices, {len(todo)} models", flush=True)
        models = []
        for c in todo:
            m = pbp.build_model(c["model"], pretrained=False, regularise=False)
            ck = torch.load(os.path.join(pbp.P.ckpt_dir, f"best_{c['exp']}.pth"),
                            map_location=pbp.DEVICE, weights_only=False)
            m.load_state_dict(ck["model_state_dict"]); m.eval(); print("  loaded", c["exp"], flush=True)
            models.append(m)
        outs = [[] for _ in todo]
        ds = RawDS(df, ds_cfg["npy_dir"], native)
        nb = (len(ds) + batch - 1) // batch
        pool = ThreadPoolExecutor(8)

        def make(bi):
            return torch.stack([ds[i] for i in range(bi * batch, min(len(ds), (bi + 1) * batch))])

        pending = {bi: pool.submit(make, bi) for bi in range(min(12, nb))}
        t0 = time.time()
        with torch.no_grad():
            for bi in range(nb):
                x = pending.pop(bi).result()
                if bi + 12 < nb:
                    pending[bi + 12] = pool.submit(make, bi + 12)
                x = x.to(pbp.DEVICE, non_blocking=True)
                for k, (c, m) in enumerate(zip(todo, models)):
                    outs[k].append(m(prep(x, c["hu"], c["size"])).squeeze(1).float().cpu().numpy())
                if bi % 200 == 0:
                    print(f"  batch {bi}/{nb}  {time.time()-t0:.0f}s", flush=True)
        for c, o in zip(todo, outs):
            lg = np.concatenate(o).astype(np.float32)
            np.savez_compressed(os.path.join(pbp.P.cache_dir, f"logits_{c['exp']}_{split}.npz"),
                                logits=lg, nifti_slice_idx=df["nifti_slice_idx"].values,
                                label=df[pbp.LABEL_COL].values,
                                study=df["StudyInstanceUID"].values.astype(str))
            print(f"  saved {c['exp']} {split}", flush=True)
        del models
        torch.cuda.empty_cache()


if __name__ == "__main__":
    import faulthandler; faulthandler.dump_traceback_later(240, exit=False)
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="+", default=["masked", "dicom", "crop"])
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    for g in a.groups:
        run_group(g, a.batch)
    print("ALL DONE", flush=True)
