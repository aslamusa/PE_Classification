"""
Adds the 512-px Swin-Tiny and FocalNet-Small to the revision analyses (inference only).
Same rules as analysis_s1_stats.py: top-3 mean patient score, percentile bootstrap CI (1,000, seed 42),
DeLong + Holm, threshold from the validation set, Platt / temperature / isotonic calibration.
Reads the logit caches, writes OUTPUT/analiz_cache/s1_results_512.json (+ pickle) and data_s1 ROC files.
"""
import os, sys, json, itertools
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # pe_benchmark_pipeline.py
import numpy as np, pandas as pd, torch
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
import pe_benchmark_pipeline as pbp

BASE = os.environ.get("PE_BASE_DIR", os.getcwd())   # folder that contains OUTPUT/ (set PE_BASE_DIR or cd into it)
AC = os.path.join(BASE, "OUTPUT", "analiz_cache"); CACHE = os.path.join(AC, "cache")
DAT = os.path.join(os.environ.get("PE_PAPER_DIR", os.path.join(BASE, "paper_fragments")), "data_s1")
SEED, B = 42, 1000
M7 = ["efficientnet_b0", "resnet50", "densenet121", "efficientnetv2_s", "swin_tiny", "focalnet_small", "convnext_small"]
# key -> cache experiment name
EXP = {m: f"masked_clean_{m}" for m in M7}
EXP["swin_tiny_512"] = "masked_clean_swin_tiny_512"; EXP["focalnet_small_512"] = "masked_clean_focalnet_small_512"
ALL = list(EXP)
_c = {}


def ptab(key, split):
    k = (key, split)
    if k in _c:
        return _c[k]
    z = np.load(os.path.join(CACHE, f"logits_{EXP[key]}_{split}.npz"), allow_pickle=True)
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
    return dict(thr=float(thr), sens=sens, spec=spec, prec=prec, f1=2 * prec * sens / max(prec + sens, 1e-12), tp=tp, fp=fp, fn=fn, tn=tn)


R = {}
lab = ptab("convnext_small", "test").label.values
for k in ALL:
    assert (ptab(k, "test").study.values == ptab("convnext_small", "test").study.values).all()
# ---- AUCs
full = {}
for k in ALL:
    tt, tv = ptab(k, "test"), ptab(k, "val")
    lo, hi = pbp.bootstrap_auc_ci(tt["top3"].values, tt.label.values, n_boot=B, seed=SEED)
    thr = youden(tv.label.values, tv["top3"].values)
    full[k] = dict(auc=float(roc_auc_score(tt.label, tt["top3"])), lo=lo, hi=hi, auc_max=float(roc_auc_score(tt.label, tt["max"])),
                   auc_top5=float(roc_auc_score(tt.label, tt["top5"])), val_auc=float(roc_auc_score(tv.label, tv["top3"])),
                   slice_auc=tt.attrs["slice_auc"], op=op_point(tt.label.values, tt["top3"].values, thr))
R["full"] = full
# ---- DeLong, all 36 pairs among the nine masked models, Holm over 36
sc = {k: ptab(k, "test")["top3"].values for k in ALL}
rows = []
for a, b in itertools.combinations(ALL, 2):
    a1, a2, diff, z, p = pbp.delong_test(sc[a], sc[b], lab)
    se = abs(diff / z) if z and np.isfinite(z) and z != 0 else np.nan
    rows.append(dict(a=a, b=b, auc_a=a1, auc_b=a2, diff=diff, lo=diff - 1.96 * se, hi=diff + 1.96 * se, p=p))
dl = pd.DataFrame(rows); dl["p_holm"] = holm(dl.p.values)
R["delong"] = dl.to_dict("records"); R["delong_nominal"] = int((dl.p < 0.05).sum()); R["delong_holm"] = int((dl.p_holm < 0.05).sum())
dl.to_csv(os.path.join(AC, "s1_delong_top3_9models.csv"), index=False)
CNN4 = ["convnext_small", "efficientnetv2_s", "densenet121", "resnet50"]
sub = dl[((dl.a.isin(["swin_tiny_512", "focalnet_small_512"])) & dl.b.isin(CNN4)) | ((dl.b.isin(["swin_tiny_512", "focalnet_small_512"])) & dl.a.isin(CNN4))]
R["tr512_vs_cnn_min_p"] = float(sub.p.min()); R["tr512_vs_cnn_min_p_holm"] = float(sub.p_holm.min())
R["tr512_vs_cnn_max_abs_diff"] = float(sub["diff"].abs().max())
R["tr512_vs_convnext"] = {r.a if r.a != "convnext_small" else r.b: float(r["diff"] if r.a != "convnext_small" else -r["diff"]) for _, r in sub.iterrows() if "convnext_small" in (r.a, r.b)}


def pair(a, b):
    r = dl[((dl.a == a) & (dl.b == b)) | ((dl.a == b) & (dl.b == a))].iloc[0]
    sg = 1 if r.a == a else -1
    return dict(d=float(sg * r["diff"]), lo=float(r.lo if sg == 1 else -r.hi), hi=float(r.hi if sg == 1 else -r.lo), p=float(r.p), p_holm=float(r.p_holm))


R["gain_swin"] = pair("swin_tiny_512", "swin_tiny"); R["gain_focal"] = pair("focalnet_small_512", "focalnet_small")
R["swin512_vs_focal512"] = pair("swin_tiny_512", "focalnet_small_512")
R["sub_rows"] = {f"{a}|{b}": pair(a, b) for a in ("swin_tiny_512", "focalnet_small_512") for b in CNN4}
# ---- operating point rows already in full; train info
info = {}
for k in ("swin_tiny_512", "focalnet_small_512"):
    sj = json.load(open(os.path.join(BASE, "OUTPUT", "results", EXP[k], "summary.json")))
    info[k] = dict(best_epoch=sj.get("best_epoch"), train_min=sj.get("total_train_min"))
R["info512"] = info
# ---- calibration (same as the main analysis)
eps = 1e-6
lg = lambda p: np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))


def slope_int(p, y):
    z = lg(np.clip(p, 1e-3, 1 - 1e-3)).reshape(-1, 1)
    lr = LogisticRegression(penalty=None, max_iter=1000).fit(z, y); return float(lr.coef_[0, 0]), float(lr.intercept_[0])


calib = {}
for k in ALL:
    tv, tt = ptab(k, "val"), ptab(k, "test"); yv, yt = tv.label.values, tt.label.values; sv, st = tv["top3"].values, tt["top3"].values
    zv, zt = lg(sv), lg(st); T = pbp.fit_temperature(zv, yv)
    pl = LogisticRegression(penalty=None, max_iter=1000).fit(zv.reshape(-1, 1), yv); a_, b_ = float(pl.coef_[0, 0]), float(pl.intercept_[0])
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(sv, yv)
    P = {"raw": st, "temperature": 1 / (1 + np.exp(-zt / T)), "platt": 1 / (1 + np.exp(-(a_ * zt + b_))), "isotonic": iso.predict(st)}
    out = {"T": T, "platt_a": a_, "platt_b": b_, "naive_brier": float(yt.mean() * (1 - yt.mean())), "auc": float(roc_auc_score(yt, st))}
    for n, p in P.items():
        sl, ic = slope_int(p, yt)
        out[n] = dict(brier=float(brier_score_loss(yt, p)), ece=pbp.expected_calibration_error(p, yt)[0], slope=sl, intercept=ic, mean=float(p.mean()))
    calib[k] = out
R["calib"] = calib
# ---- ROC data
for k in ("swin_tiny_512", "focalnet_small_512"):
    t = ptab(k, "test"); fpr, tpr, _ = roc_curve(t.label, t["top3"]); ix = np.unique(np.linspace(0, len(fpr) - 1, 80).astype(int))
    NL = chr(10)
    open(os.path.join(DAT, f"roc_masked_{k}.dat"), "w").write("fpr tpr" + NL + NL.join(f"{fpr[i]:.5f} {tpr[i]:.5f}" for i in ix) + NL)
json.dump(R, open(os.path.join(AC, "s1_results_512.json"), "w"), indent=1, default=float)
pd.to_pickle({"R": R, "full": full, "dl": dl, "calib": calib}, os.path.join(AC, "s1_objects_512.pkl"))
print("STATS512 DONE")
for k in ("swin_tiny_512", "focalnet_small_512"):
    print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in full[k].items() if a != "op"}, full[k]["op"])
print({k: R[k] for k in ("gain_swin", "gain_focal", "tr512_vs_cnn_min_p", "tr512_vs_cnn_min_p_holm", "delong_nominal", "delong_holm")})
