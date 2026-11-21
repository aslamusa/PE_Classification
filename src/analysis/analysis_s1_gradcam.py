"""
Grad-CAM for ConvNeXt-Small (masked_clean), with patients classified at the
validation-derived top-3 threshold (instead of the test-set Youden threshold).
Same procedure as `stage_gradcam` (10 patients per outcome type, seed 42, slice with the
highest probability, layer stages.3.blocks.2.conv_dw). Inference only.
Writes figures to <PE_PAPER_DIR>/figures and the selection table to OUTPUT/analiz_cache.
"""
import os, sys, json
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # pe_benchmark_pipeline.py
import numpy as np, pandas as pd, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pe_benchmark_pipeline as pbp

BASE = os.environ.get("PE_BASE_DIR", os.getcwd())   # folder that contains OUTPUT/ (set PE_BASE_DIR or cd into it)
AC = os.path.join(BASE, "OUTPUT", "analiz_cache")
FIG = os.path.join(os.environ.get("PE_PAPER_DIR", os.path.join(BASE, "paper_fragments")), "figures")
pbp.P = pbp.Paths(BASE)
pbp.P.ckpt_dir = os.path.join(AC, "checkpoints")
R = json.load(open(os.path.join(AC, "s1_results.json")))
thr = R["thr_val_patient_top3_convnext"]
ds_cfg = pbp.get_datasets()["masked_clean"]
df = pbp.load_split_df(ds_cfg); df = df[df["split"] == "test"].reset_index(drop=True)
z = np.load(os.path.join(AC, "cache", "logits_masked_clean_convnext_small_test.npz"), allow_pickle=True)
assert (z["nifti_slice_idx"] == df["nifti_slice_idx"].values).all()
df["prob"] = torch.sigmoid(torch.from_numpy(z["logits"])).numpy().astype(np.float64)
rows = []
for s, g in df.groupby("StudyInstanceUID"):
    ps = np.sort(g["prob"].values)[::-1]
    rows.append({"study": s, "label": int(g[pbp.LABEL_COL].max()), "top3": float(ps[:3].mean())})
dfh = pd.DataFrame(rows)
dfh["pred"] = (dfh["top3"] >= thr).astype(int)
dfh["rtype"] = np.where(dfh.label == 1, np.where(dfh.pred == 1, "TP", "FN"), np.where(dfh.pred == 1, "FP", "TN"))
counts = dfh["rtype"].value_counts().to_dict()
print("threshold", thr, counts)
json.dump({"thr": thr, "counts": counts}, open(os.path.join(AC, "s1_gradcam_counts.json"), "w"))

model, _ = pbp.load_checkpoint("convnext_small", "masked_clean_convnext_small")
cam_fn = pbp.GradCAM(model)
colors = {"TP": "#27AE60", "FP": "#E74C3C", "FN": "#E67E22", "TN": "#2980B9"}
names = {"TP": "True positive", "FP": "False positive", "FN": "False negative", "TN": "True negative"}
sel = []
for rtype in ("TP", "FP", "FN", "TN"):
    pool = dfh[dfh.rtype == rtype]
    sample = pool.sample(min(10, len(pool)), random_state=pbp.SEED)
    items = []
    for _, r in sample.iterrows():
        g = df[df["StudyInstanceUID"] == r["study"]]
        best = g.loc[g["prob"].idxmax()]; zz = int(best["nifti_slice_idx"])
        ch = [pbp.window_hu(pbp.read_npy_safe(ds_cfg["npy_dir"], r["study"], zz + d, zz, 512), ds_cfg["hu_min"], ds_cfg["hu_max"]) for d in (-1, 0, 1)]
        t = torch.tensor(np.stack(ch, 0), dtype=torch.float32).unsqueeze(0).to(pbp.DEVICE)
        cam, _ = cam_fn(t)
        ov, heat = pbp.make_overlay(ch[1], cam, 512)
        items.append((ch[1], heat, ov, float(best["prob"]), r["study"], zz, r["top3"]))
        sel.append({"type": rtype, "study": r["study"], "slice_idx": zz, "slice_prob": float(best["prob"]), "patient_top3": r["top3"]})
    # 3-case figure (CT, Grad-CAM, overlay)
    n = min(3, len(items))
    fig, ax = plt.subplots(n, 3, figsize=(9.5, 3.2 * n)); ax = ax[np.newaxis, :] if n == 1 else ax
    for i in range(n):
        for j in range(3):
            ax[i, j].imshow(items[i][j], cmap="gray" if j == 0 else None, vmin=0, vmax=1); ax[i, j].axis("off")
        ax[i, 0].text(0.03, 0.96, f"P = {items[i][3]:.2f}", transform=ax[i, 0].transAxes, color="white", fontsize=12, va="top")
    for a, tt in zip(ax[0], ("CT slice", "Grad-CAM", "Overlay")):
        a.set_title(tt, fontsize=12)
    fig.suptitle(names[rtype], fontweight="bold", color=colors[rtype], fontsize=13)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"gradcam_{rtype}_top3.png"), dpi=150); plt.close(fig)
    # all-cases overview: overlay thumbnails, 2 x 5
    fig, ax = plt.subplots(2, 5, figsize=(12, 5.6))
    for a in ax.ravel():
        a.axis("off")
    for k, it in enumerate(items):
        a = ax[k // 5, k % 5]; a.imshow(it[2]); a.set_title(f"P = {it[3]:.2f}", fontsize=11)
    fig.suptitle(f"{names[rtype]} (n = {len(items)})", fontweight="bold", color=colors[rtype], fontsize=13)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"gradcam_{rtype}_full.pdf")); fig.savefig(os.path.join(AC, f"s1_gradcam_{rtype}_full_preview.png"), dpi=110); plt.close(fig)
pd.DataFrame(sel).to_csv(os.path.join(AC, "s1_gradcam_selection.csv"), index=False)
print("GRADCAM DONE")
