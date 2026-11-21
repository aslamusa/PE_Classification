"""
Statistics for the revision: (1) Swin-Tiny / FocalNet-Small at 512 px on RAW (unmasked) images,
(2) the masking effect over all nine configurations (paired DeLong + Holm, pooled gain, sign test),
(3) the ConvNeXt-Small seed repeats (masked, same split).
Same rules as analysis_s1_stats.py: top-3 mean patient score, percentile bootstrap CI (1,000, seed 42), DeLong + Holm.
Reads the float32 logit caches; the seed runs use their saved float32 test patient scores.
Writes OUTPUT/analiz_cache/s1_results_raw512.json
"""
import os, sys, json
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # pe_benchmark_pipeline.py
import numpy as np, pandas as pd, torch
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve
import pe_benchmark_pipeline as pbp

BASE = os.environ.get("PE_BASE_DIR", os.getcwd())   # folder that contains OUTPUT/ (set PE_BASE_DIR or cd into it)
AC = os.path.join(BASE, "OUTPUT", "analiz_cache"); CACHE = os.path.join(AC, "cache")
SEED, B = 42, 1000
M7 = ["efficientnet_b0", "resnet50", "densenet121", "efficientnetv2_s", "swin_tiny", "focalnet_small", "convnext_small"]
CFG9 = M7 + ["swin_tiny_512", "focalnet_small_512"]
_c = {}


def ptab(exp, split):
    k = (exp, split)
    if k in _c:
        return _c[k]
    z = np.load(os.path.join(CACHE, f"logits_{exp}_{split}.npz"), allow_pickle=True)
    prob = torch.sigmoid(torch.from_numpy(z["logits"])).numpy()
    d = pd.DataFrame({"study": z["study"].astype(str), "p": prob.astype(np.float64), "y": z["label"].astype(int)})
    rows = []
    for s, g in d.groupby("study"):
        ps = np.sort(g["p"].values)[::-1]
        rows.append((s, int(g["y"].max()), ps[0], ps[:3].mean(), ps[:5].mean(), len(g)))
    t = pd.DataFrame(rows, columns=["study", "label", "max", "top3", "top5", "n"])
    t.attrs["slice_auc"] = float(roc_auc_score(d["y"], d["p"]))
    _c[k] = t
    return t


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def youden(y, s):
    fpr, tpr, thr = roc_curve(y, s); return float(thr[np.argmax(tpr - fpr)])


def op_point(y, s, thr):
    pred = s >= thr
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1); prec = tp / max(tp + fp, 1)
    return dict(thr=float(thr), sens=sens, spec=spec, prec=prec, f1=2 * prec * sens / max(prec + sens, 1e-12))


def ddiff(s1, s2, y):
    a1, a2, diff, z, p = pbp.delong_test(s1, s2, y)
    se = abs(diff / z) if z and np.isfinite(z) and z != 0 else np.nan
    return float(diff), float(diff - 1.96 * se), float(diff + 1.96 * se), float(p)


R = {}
RAW = lambda k: f"dicom_clean_{k}"
MAS = lambda k: f"masked_clean_{k}"
lab = ptab(MAS("convnext_small"), "test").label.values
for k in ("swin_tiny_512", "focalnet_small_512"):
    assert (ptab(RAW(k), "test").study.values == ptab(MAS("convnext_small"), "test").study.values).all()

# ---- (1) raw 512 transformers
full = {}
for k in ("swin_tiny_512", "focalnet_small_512"):
    tt, tv = ptab(RAW(k), "test"), ptab(RAW(k), "val")
    lo, hi = pbp.bootstrap_auc_ci(tt["top3"].values, tt.label.values, n_boot=B, seed=SEED)
    thr = youden(tv.label.values, tv["top3"].values)
    sj = json.load(open(os.path.join(BASE, "OUTPUT", "results", RAW(k), "summary.json")))
    full[k] = dict(auc=float(roc_auc_score(tt.label, tt["top3"])), lo=lo, hi=hi, auc_max=float(roc_auc_score(tt.label, tt["max"])),
                   auc_top5=float(roc_auc_score(tt.label, tt["top5"])), val_auc=float(roc_auc_score(tv.label, tv["top3"])),
                   slice_auc=tt.attrs["slice_auc"], op=op_point(tt.label.values, tt["top3"].values, thr),
                   best_epoch=sj["best_epoch"], train_h=sj["total_train_min"] / 60)
R["raw512"] = full

# ---- (2) masking effect over nine configurations
rows = []
for k in CFG9:
    e_r, e_m = (RAW(k), MAS(k))
    tr, tm = ptab(e_r, "test"), ptab(e_m, "test")
    assert (tr.study.values == tm.study.values).all()
    d, lo, hi, p = ddiff(tm["top3"].values, tr["top3"].values, tm.label.values)
    rows.append(dict(m=k, raw=float(roc_auc_score(tr.label, tr["top3"])), masked=float(roc_auc_score(tm.label, tm["top3"])), d=d, lo=lo, hi=hi, p=p))
ad = holm([r["p"] for r in rows])
for r, a in zip(rows, ad):
    r["p_holm"] = float(a)
R["mask_pairs9"] = rows
rng = np.random.default_rng(SEED); gains = []
S = {k: (ptab(RAW(k), "test")["top3"].values, ptab(MAS(k), "test")["top3"].values) for k in CFG9}
n = len(lab)
for _ in range(2000):
    idx = rng.integers(0, n, n)
    if len(np.unique(lab[idx])) < 2:
        continue
    gains.append(np.mean([roc_auc_score(lab[idx], S[k][1][idx]) - roc_auc_score(lab[idx], S[k][0][idx]) for k in CFG9]))
gains = np.array(gains)
dd = [r["d"] for r in rows]
npos = int(sum(x > 0 for x in dd))
R["mask_pooled9"] = dict(mean=float(np.mean(dd)), lo=float(np.percentile(gains, 2.5)), hi=float(np.percentile(gains, 97.5)),
                         p_boot=float(2 * min((gains <= 0).mean(), (gains >= 0).mean())), n_pos=npos, n=len(dd),
                         min=float(min(dd)), max=float(max(dd)), p_sign=float(stats.binomtest(npos, len(dd), 0.5).pvalue),
                         n_holm_sig=int(sum(r["p_holm"] < 0.05 for r in rows)), n_nominal_sig=int(sum(r["p"] < 0.05 for r in rows)))
# the 512-px-only subset (the two transformers) as a descriptive contrast
R["mask_512_transformers_mean"] = float(np.mean([r["d"] for r in rows if r["m"].endswith("_512")]))

# ---- (3) ConvNeXt-Small seeds (masked); seed 42 = benchmark run
seeds = {}
t42 = ptab(MAS("convnext_small"), "test")
s42 = dict(seed=42, auc=float(roc_auc_score(t42.label, t42["top3"])), slice_auc=t42.attrs["slice_auc"],
           val_auc=float(roc_auc_score(ptab(MAS("convnext_small"), "val").label, ptab(MAS("convnext_small"), "val")["top3"])))
s42["lo"], s42["hi"] = pbp.bootstrap_auc_ci(t42["top3"].values, t42.label.values, n_boot=B, seed=SEED)
sj42 = json.load(open(os.path.join(AC, "results", "masked_clean_convnext_small", "summary.json")))
s42.update(best_epoch=sj42["best_epoch"], train_h=sj42["total_train_min"] / 60)
seeds[42] = s42
score = {42: t42["top3"].values}
for sd in (1, 2, 3):
    d = os.path.join(BASE, "OUTPUT", "results", f"masked_clean_convnext_small_seed{sd}")
    t = pd.read_csv(os.path.join(d, "test_patient_scores.csv")).set_index("study").loc[t42.study.values].reset_index()
    assert (t.label.values == t42.label.values).all()
    sj = json.load(open(os.path.join(d, "summary.json")))
    lo, hi = pbp.bootstrap_auc_ci(t["top3"].values, t.label.values, n_boot=B, seed=SEED)
    seeds[sd] = dict(seed=sd, auc=float(roc_auc_score(t.label, t["top3"])), lo=lo, hi=hi, slice_auc=float(sj["slice_auc"]),
                     val_auc=float(sj["val_hasta_auc"]), best_epoch=sj["best_epoch"], train_h=sj["total_train_min"] / 60)
    score[sd] = t["top3"].values
a = np.array([seeds[k]["auc"] for k in (42, 1, 2, 3)])
R["seeds"] = {str(k): v for k, v in seeds.items()}
R["seed_summary"] = dict(mean=float(a.mean()), sd=float(a.std(ddof=1)), min=float(a.min()), max=float(a.max()),
                         slice_mean=float(np.mean([seeds[k]["slice_auc"] for k in seeds])),
                         slice_sd=float(np.std([seeds[k]["slice_auc"] for k in seeds], ddof=1)))
best = max(seeds, key=lambda k: seeds[k]["auc"]); worst = min(seeds, key=lambda k: seeds[k]["auc"])
dlt = ddiff(score[best], score[worst], t42.label.values)
R["seed_best_vs_worst"] = dict(best=best, worst=worst, d=dlt[0], lo=dlt[1], hi=dlt[2], p=dlt[3])
# mean of the four runs against every other masked model (single-run AUCs)
oth = {k: float(roc_auc_score(ptab(MAS(k), "test").label, ptab(MAS(k), "test")["top3"])) for k in CFG9 if k != "convnext_small"}
R["seed_mean_minus_other"] = {k: float(a.mean() - v) for k, v in oth.items()}
# each seed run vs the best non-ConvNeXt model of the benchmark (EfficientNetV2-S), paired DeLong
ev = ptab(MAS("efficientnetv2_s"), "test")["top3"].values
R["seed_vs_effv2"] = {str(k): dict(zip(("d", "lo", "hi", "p"), ddiff(score[k], ev, t42.label.values))) for k in score}
json.dump(R, open(os.path.join(AC, "s1_results_raw512.json"), "w"), indent=1, default=float)
print(json.dumps(R, indent=1, default=float))
