"""
Swin-Tiny and FocalNet-Small at 512x512 (lung-masked input).

Wrapper around pe_benchmark_pipeline.py, which is NOT modified.  It registers two extra
model keys, so that the benchmark protocol (loss, sampler, optimiser, schedule, early
stopping, split, seed, HU window) is used unchanged and only the input size differs:

    swin_tiny_512      swin_tiny_patch4_window7_224, img_size=512, window_size=8
    focalnet_small_512 focalnet_small_srf.ms_in1k (timm FocalNet has no fixed grid: no img_size argument, any input size works)

(window 8 instead of 7, because the feature maps are 128/64/32/16 and 128 is not divisible
by 7; the pretrained relative-position-bias table is interpolated by timm.)

Usage (from any folder; --base-dir is the folder that contains OUTPUT/):
    python pe_transformer_512.py --base-dir <BASE> smoke
    python pe_transformer_512.py --base-dir <BASE> train --model swin_tiny_512
    python pe_transformer_512.py --base-dir <BASE> train --model focalnet_small_512
Results go to OUTPUT/results/masked_clean_<model>/ and OUTPUT/checkpoints/ like every other run.
"""
import os
import sys
import time
import argparse
import importlib.util

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("pe", os.path.join(HERE, "..", "pe_benchmark_pipeline.py"))
pe = importlib.util.module_from_spec(spec)
sys.modules["pe"] = pe
spec.loader.exec_module(pe)

import torch
import timm

VARIANTS = {
    "swin_tiny_512": ("swin_tiny_patch4_window7_224", dict(img_size=512, window_size=8)),
    "focalnet_small_512": ("focalnet_small_srf.ms_in1k", dict()),
}
for k, (name, _) in VARIANTS.items():
    pe.MODEL_REGISTRY[k] = name

_orig_get_img_size = pe.get_img_size


def get_img_size(model_key, ds_size):
    if model_key in VARIANTS:
        return ds_size                      # 512 for masked_clean
    return _orig_get_img_size(model_key, ds_size)


def build_model(model_key, pretrained=True, regularise=True):
    torch.cuda.empty_cache()
    name = pe.MODEL_REGISTRY[model_key]
    kwargs = dict(pretrained=pretrained, in_chans=3, num_classes=1)
    if regularise:
        kwargs["drop_rate"] = pe.TRAIN_CFG["drop_rate"]
        if not any(s in name for s in pe.NO_DROP_PATH):
            kwargs["drop_path_rate"] = pe.TRAIN_CFG["drop_path_rate"]
    kwargs.update(VARIANTS.get(model_key, (None, {}))[1])
    return timm.create_model(name, **kwargs).to(pe.DEVICE)


pe.get_img_size = get_img_size
pe.build_model = build_model


def smoke(args):
    import numpy as np
    for key in VARIANTS:
        torch.cuda.reset_peak_memory_stats()
        m = pe.build_model(key, pretrained=True)
        n = sum(p.numel() for p in m.parameters()) / 1e6
        sd = m.state_dict()
        rp = [(k, tuple(v.shape)) for k, v in sd.items() if "relative_position_bias_table" in k][:2]
        opt = torch.optim.AdamW(m.parameters(), lr=pe.get_lr(key))
        x = torch.rand(32, 3, 512, 512, device=pe.DEVICE)
        y = torch.randint(0, 2, (32,), device=pe.DEVICE).float()
        crit = pe.FocalLoss(0.65, 2.0)
        m.train()
        ts = []
        for i in range(4):
            torch.cuda.synchronize(); t0 = time.time()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = crit(m(x).squeeze(1), y)
            loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize(); ts.append(time.time() - t0)
        print(f"{key}: params {n:.1f} M | lr {pe.get_lr(key)} | rel-pos tables {rp} | "
              f"step (batch 32) {np.mean(ts[1:]):.2f} s | peak VRAM "
              f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB | loss {loss.item():.4f}")
        del m, opt, x
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", required=True)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--steps-per-epoch", type=int)
    sub = ap.add_subparsers(dest="stage", required=True)
    sub.add_parser("smoke").set_defaults(func=smoke)
    t = sub.add_parser("train")
    t.add_argument("--model", required=True, choices=list(VARIANTS))
    t.add_argument("--exp-suffix", default="")
    t.add_argument("--dataset", default="masked_clean", choices=["masked_clean", "dicom_clean"])
    t.add_argument("--num-workers", type=int, default=0)
    t.set_defaults(func=lambda a: pe.run_experiment(
        a.model, f"{a.dataset}_{a.model}{a.exp_suffix}", dict(pe.get_datasets()[a.dataset])))
    args = ap.parse_args()
    pe.P = pe.Paths(os.path.abspath(args.base_dir))
    pe.P.make_dirs()
    if getattr(args, "num_workers", 0):
        pe.TRAIN_CFG["num_workers"] = args.num_workers
    if args.epochs:
        pe.TRAIN_CFG["num_epochs"] = args.epochs
    if args.steps_per_epoch:
        pe.TRAIN_CFG["steps_per_epoch"] = args.steps_per_epoch
    print(f"device {pe.DEVICE} | stage {args.stage}")
    args.func(args)


if __name__ == "__main__":
    main()
