"""External validation statistics for the 512-px transformers, computed exactly as for ConvNeXt-Small in
analysis_s1_stats.py: thresholds fixed on the RSNA validation set (top-3 patient rule and slice rule),
patient-clustered bootstrap CI for the slice-level AUC (1000 resamples, seed 42), Clopper-Pearson CI for
patient-level sensitivity. ConvNeXt-Small is recomputed as a check against the manuscript values."""
import os, json
import numpy as np, pandas as pd, torch
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve

AC = os.path.join(os.environ.get("PE_BASE_DIR", os.getcwd()), "OUTPUT", "analiz_cache")
B, SEED = 1000, 42
EXP = {"convnext_small_224to512": "masked_clean_convnext_small",
       "swin_tiny_512": "masked_clean_swin_tiny_512",
       "focalnet_small_512": "masked_clean_focalnet_small_512"}


def youden(y, s):
    fpr, tpr, thr = roc_curve(y, s)
    return float(thr[np.argmax(tpr - fpr)])


def op_point(y, s, thr):
    pred = s >= thr
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1)
    return dict(thr=float(thr), sens=sens, spec=spec, tp=tp, fp=fp, fn=fn, tn=tn)


def clopper(k, n, a=0.05):
    lo = 0.0 if k == 0 else stats.beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - a / 2, k + 1, n - k)
    return float(lo), float(hi)


def val_thresholds(exp):
    z = np.load(os.path.join(AC, "cache", f"logits_{exp}_val.npz"), allow_pickle=True)
    prob = torch.sigmoid(torch.from_numpy(z["logits"])).numpy().astype(np.float64)
    d = pd.DataFrame({"study": z["study"].astype(str), "p": prob, "y": z["label"].astype(int)})
    rows = []
    for s, g in d.groupby("study"):
        ps = np.sort(g["p"].values)[::-1]
        rows.append((int(g["y"].max()), ps[:3].mean()))
    t = np.array(rows)
    return youden(d["y"].values, d["p"].values), youden(t[:, 0].astype(int), t[:, 1])


def clustered_boot_auc(d):
    rng = np.random.default_rng(SEED)
    groups = {k: (g.has_emboli.values, g.prob.values) for k, g in d.groupby(["dataset", "patient_id"])}
    keys = list(groups); aucs = []
    for _ in range(B):
        ch = rng.integers(0, len(keys), len(keys))
        y = np.concatenate([groups[keys[i]][0] for i in ch]); p = np.concatenate([groups[keys[i]][1] for i in ch])
        if len(np.unique(y)) > 1:
            aucs.append(roc_auc_score(y, p))
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def load(model):
    if model.startswith("convnext"):
        d = os.path.join(AC, "results", "external_validation")
        return (pd.read_csv(os.path.join(d, "slice_level_predictions.csv"), dtype={"patient_id": str}),
                pd.read_csv(os.path.join(d, "patient_level_predictions.csv"), dtype={"patient_id": str}))
    d = os.path.join(AC, "results", "external_validation_512")
    sl = pd.read_csv(os.path.join(d, f"slice_level_predictions_{model}.csv"), dtype={"patient_id": str})
    pa = pd.read_csv(os.path.join(d, f"patient_level_predictions_{model}.csv"), dtype={"patient_id": str})
    return sl, pa


out = {}
for model, exp in EXP.items():
    thr_s, thr_p = val_thresholds(exp)
    ed, ep = load(model)
    r = {"thr_val_slice": thr_s, "thr_val_patient_top3": thr_p}
    for key, sub in (("FUMPE", ed[ed.dataset == "FUMPE"]), ("CADPE", ed[ed.dataset == "CADPE"]), ("Combined", ed)):
        lo, hi = clustered_boot_auc(sub)
        r[f"{key}_slice"] = dict(n=len(sub), pos=int(sub.has_emboli.sum()), auc=float(roc_auc_score(sub.has_emboli, sub.prob)),
                                 lo=lo, hi=hi, op=op_point(sub.has_emboli.values, sub.prob.values, thr_s))
    for key, sub in (("FUMPE", ep[ep.dataset == "FUMPE"]), ("CADPE", ep[ep.dataset == "CADPE"]), ("Combined", ep)):
        y, s = sub.patient_label.values, sub.patient_score.values
        pos = s[y == 1]; tp = int((pos >= thr_p).sum()); n = len(pos)
        r[f"{key}_patient"] = dict(n=len(sub), pos=int(y.sum()), neg=int((y == 0).sum()), tp=tp, sens=tp / n, sens_ci=clopper(tp, n))
    out[model] = r
json.dump(out, open(os.path.join(AC, "results", "external_validation_512", "ext_stats_val_threshold.json"), "w"), indent=1, default=float)
for m, r in out.items():
    print(m, "thr_slice %.4f thr_pat %.4f" % (r["thr_val_slice"], r["thr_val_patient_top3"]))
    for k in ("FUMPE", "CADPE", "Combined"):
        s = r[f"{k}_slice"]; p = r[f"{k}_patient"]
        print("  %-8s slice AUC %.4f [%.4f, %.4f] sens %.3f spec %.3f | patient sens %.3f (%d/%d) [%.3f, %.3f]" % (
            k, s["auc"], s["lo"], s["hi"], s["op"]["sens"], s["op"]["spec"], p["sens"], p["tp"], p["pos"], *p["sens_ci"]))
