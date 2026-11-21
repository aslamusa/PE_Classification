"""
Float32 slice-logit cache for the two 512-px transformers trained on RAW (unmasked) DICOM slices,
same procedure as analysis_s1_logits.py. Models are built as in src/experiments/pe_transformer_512.py.
Writes OUTPUT/analiz_cache/cache/logits_dicom_clean_<model>_512_<split>.npz
"""
import os, sys, time
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # pe_benchmark_pipeline.py
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch, timm
import analysis_s1_logits as a
pbp = a.pbp

CK = os.path.join(a.BASE, "OUTPUT", "checkpoints")  # raw-512 checkpoints live here
MODELS = {"swin_tiny_512": ("swin_tiny_patch4_window7_224", dict(img_size=512, window_size=8)),
          "focalnet_small_512": ("focalnet_small_srf.ms_in1k", {})}
ds_cfg = pbp.get_datasets()["dicom_clean"]
df_all = pbp.load_split_df(ds_cfg)
for split in ("val", "test"):
    df = df_all[df_all["split"] == split].reset_index(drop=True)
    ds = a.RawDS(df, ds_cfg["npy_dir"], 512)
    names, models = [], []
    for key, (tname, kw) in MODELS.items():
        out = os.path.join(pbp.P.cache_dir, f"logits_dicom_clean_{key}_{split}.npz")
        if os.path.exists(out):
            continue
        m = timm.create_model(tname, pretrained=False, in_chans=3, num_classes=1, **kw).to(pbp.DEVICE)
        ck = torch.load(os.path.join(CK, f"best_dicom_clean_{key}.pth"), map_location=pbp.DEVICE, weights_only=False)
        m.load_state_dict(ck["model_state_dict"]); m.eval()
        names.append(key); models.append(m); print("loaded", key, flush=True)
    if not models:
        continue
    batch = 32
    nb = (len(ds) + batch - 1) // batch
    pool = ThreadPoolExecutor(8)
    make = lambda bi: torch.stack([ds[i] for i in range(bi * batch, min(len(ds), (bi + 1) * batch))])
    pending = {bi: pool.submit(make, bi) for bi in range(min(12, nb))}
    outs = [[] for _ in models]; t0 = time.time()
    with torch.no_grad():
        for bi in range(nb):
            x = pending.pop(bi).result()
            if bi + 12 < nb:
                pending[bi + 12] = pool.submit(make, bi + 12)
            x = x.to(pbp.DEVICE)
            xx = a.prep(x, a.DEF_HU, 512)
            for k, m in enumerate(models):
                outs[k].append(m(xx).squeeze(1).float().cpu().numpy())
            if bi % 200 == 0:
                print(f"[{split}] batch {bi}/{nb} {time.time()-t0:.0f}s", flush=True)
    for key, o in zip(names, outs):
        np.savez_compressed(os.path.join(pbp.P.cache_dir, f"logits_dicom_clean_{key}_{split}.npz"),
                            logits=np.concatenate(o).astype(np.float32), nifti_slice_idx=df["nifti_slice_idx"].values,
                            label=df[pbp.LABEL_COL].values, study=df["StudyInstanceUID"].values.astype(str))
        print("saved", key, split, flush=True)
print("ALL DONE", flush=True)
