"""
Revision analyses computed from cached float32 slice logits (no training).
Primary patient score = mean of the three highest slice probabilities (top-3).
The maximum is kept as a secondary rule. Single CI type: percentile bootstrap
over patients (1,000 resamples, seed 42).

Reads : OUTPUT/analiz_cache/cache/logits_<exp>_<split>.npz,
        OUTPUT/analiz_cache/results/<exp>/summary.json (cross-check only),
        OUTPUT/analiz_cache/results/external_validation/*.csv
Writes: OUTPUT/analiz_cache/s1_results.json and the table / data fragments
        used by the manuscript (<PE_PAPER_DIR>/tables_s1, data_s1).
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
AC = os.path.join(BASE, "OUTPUT", "analiz_cache")
CACHE = os.path.join(AC, "cache")
PAPER = os.environ.get("PE_PAPER_DIR", os.path.join(BASE, "paper_fragments"))   # output folder for LaTeX/data fragments
TAB = os.path.join(PAPER, "tables_s1"); DAT = os.path.join(PAPER, "data_s1")
for d in (TAB, DAT):
    os.makedirs(d, exist_ok=True)

MODELS = list(pbp.MODEL_REGISTRY)
NAMES = {"efficientnet_b0": "EfficientNet-B0", "resnet50": "ResNet-50", "densenet121": "DenseNet-121",
         "efficientnetv2_s": "EfficientNetV2-S", "swin_tiny": "Swin-Tiny",
         "focalnet_small": "FocalNet-Small", "convnext_small": "ConvNeXt-Small"}
VARS = {"raw": "dicom_clean", "masked": "masked_clean", "crop": "masked_crop320"}
SUMDIR = {"dicom_clean_efficientnet_b0": "dicom_efficientnet_b0",
          "masked_clean_efficientnet_b0": "masked_efficientnet_b0"}
B, SEED = 1000, 42
R = {}  # all numbers


def exp_name(var, m):
    return f"{VARS[var]}_{m}"


_cache = {}


def ptab(exp, split):
    """Patient table: label, max, top3, top5, n_slices (+ slice AUC)."""
    k = (exp, split)
    if k in _cache:
        return _cache[k]
    z = np.load(os.path.join(CACHE, f"logits_{exp}_{split}.npz"), allow_pickle=True)
    prob = torch.sigmoid(torch.from_numpy(z["logits"])).numpy()
    d = pd.DataFrame({"study": z["study"].astype(str), "p": prob.astype(np.float64),
                      "y": z["label"].astype(int)})
    rows = []
    for s, g in d.groupby("study"):
        ps = np.sort(g["p"].values)[::-1]
        rows.append((s, int(g["y"].max()), ps[0], ps[:3].mean(), ps[:5].mean(), len(g)))
    t = pd.DataFrame(rows, columns=["study", "label", "max", "top3", "top5", "n"])
    t.attrs["slice_auc"] = float(roc_auc_score(d["y"], d["p"]))
    t.attrs["slice_p"], t.attrs["slice_y"] = d["p"].values, d["y"].values
    _cache[k] = t
    return t


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(c - h), float(c + h)


def clopper(k, n, a=0.05):
    lo = 0.0 if k == 0 else stats.beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - a / 2, k + 1, n - k)
    return float(lo), float(hi)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def op_point(y, s, thr):
    pred = s >= thr
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1); prec = tp / max(tp + fp, 1)
    f1 = 2 * prec * sens / max(prec + sens, 1e-12)
    return dict(thr=float(thr), sens=sens, spec=spec, prec=prec, f1=f1, tp=tp, fp=fp, fn=fn, tn=tn)


def youden(y, s):
    fpr, tpr, thr = roc_curve(y, s)
    return float(thr[np.argmax(tpr - fpr)])


def boot_ci(s, y, B=B, seed=SEED):
    return pbp.bootstrap_auc_ci(s, y, n_boot=B, seed=seed)


def fmt_p(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def f4(x):
    return f"{x:.4f}"


def sgn(x, n=4):
    s = f"{abs(x):.{n}f}"
    return ("+" if x >= 0 else "$-$") + s


# ------------------------------------------------------------------ 1. cross-check against stored summaries
check = []
for var in VARS:
    for m in MODELS:
        e = exp_name(var, m)
        sf = os.path.join(AC, "results", SUMDIR.get(e, e), "summary.json")
        t = ptab(e, "test")
        row = {"exp": e, "slice_auc": t.attrs["slice_auc"], "auc_max": roc_auc_score(t.label, t["max"]),
               "auc_top3": roc_auc_score(t.label, t["top3"]), "auc_top5": roc_auc_score(t.label, t["top5"]),
               "n": len(t), "npos": int(t.label.sum())}
        if os.path.exists(sf):
            sj = json.load(open(sf))
            row.update({"old_max": sj["results"]["max"]["auc"], "old_top3": sj["results"]["top3"]["auc"],
                        "old_top5": sj["results"]["top5"]["auc"], "old_slice": sj["slice_auc"],
                        "val_auc_old": sj.get("val_hasta_auc"), "best_epoch": sj.get("best_epoch"),
                        "train_min": sj.get("total_train_min")})
        check.append(row)
chk = pd.DataFrame(check)
chk.to_csv(os.path.join(AC, "s1_crosscheck_vs_stored.csv"), index=False)
R["max_abs_diff_vs_stored"] = {k: float((chk[k] - chk["old_" + k.split("auc_")[-1] if k.startswith("auc_") else "old_slice"]).abs().max())
                                for k in ("auc_max", "auc_top3", "auc_top5")}
print(chk[["exp", "auc_top3", "old_top3", "auc_max", "old_max"]].to_string())

# ------------------------------------------------------------------ 2. 21-config table (top-3, val-derived threshold)
full = {}
for var in VARS:
    for m in MODELS:
        e = exp_name(var, m)
        tt, tv = ptab(e, "test"), ptab(e, "val")
        lo, hi = boot_ci(tt["top3"].values, tt.label.values)
        thr = youden(tv.label.values, tv["top3"].values)
        op = op_point(tt.label.values, tt["top3"].values, thr)
        full[(var, m)] = dict(auc=roc_auc_score(tt.label, tt["top3"]), lo=lo, hi=hi,
                              auc_max=roc_auc_score(tt.label, tt["max"]),
                              auc_top5=roc_auc_score(tt.label, tt["top5"]),
                              val_auc=roc_auc_score(tv.label, tv["top3"]), slice_auc=tt.attrs["slice_auc"],
                              op=op, n=len(tt), npos=int(tt.label.sum()))
R["full"] = {f"{v}|{m}": d for (v, m), d in full.items()}
bestep = {(r["exp"]): (r.get("best_epoch"), r.get("train_min")) for r in check}

# ------------------------------------------------------------------ 3. DeLong 21 pairs, masked, top-3
lab = ptab("masked_clean_convnext_small", "test").label.values
sc = {m: ptab(exp_name("masked", m), "test")["top3"].values for m in MODELS}
rows = []
for a, b in itertools.combinations(MODELS, 2):
    a1, a2, diff, z, p = pbp.delong_test(sc[a], sc[b], lab)
    rows.append(dict(a=a, b=b, auc_a=a1, auc_b=a2, diff=diff, p=p))
dl = pd.DataFrame(rows); dl["p_holm"] = holm(dl.p.values)
R["delong"] = dl.to_dict("records")
R["delong_nominal_sig"] = int((dl.p < 0.05).sum()); R["delong_holm_sig"] = int((dl.p_holm < 0.05).sum())
dl.to_csv(os.path.join(AC, "s1_delong_top3.csv"), index=False)


def pair(a, b):
    r = dl[((dl.a == a) & (dl.b == b)) | ((dl.a == b) & (dl.b == a))].iloc[0]
    return float(r.p), float(r.p_holm)


# ------------------------------------------------------------------ 4. paired tests: masking, cropping (top-3)
def delong_diff_ci(s1, s2, y):
    """DeLong difference with 95% CI (normal approx.)."""
    a1, a2, diff, z, p = pbp.delong_test(s1, s2, y)
    se = abs(diff / z) if z and np.isfinite(z) and z != 0 else np.nan
    return diff, diff - 1.96 * se, diff + 1.96 * se, p


mk, cr = [], []
for m in MODELS:
    tr, tm, tc = ptab(exp_name("raw", m), "test"), ptab(exp_name("masked", m), "test"), ptab(exp_name("crop", m), "test")
    assert (tr.study.values == tm.study.values).all()
    d, lo, hi, p = delong_diff_ci(tm["top3"].values, tr["top3"].values, tm.label.values)
    mk.append(dict(m=m, d=d, lo=lo, hi=hi, p=p))
    common = tm.merge(tc, on="study", suffixes=("_m", "_c"))
    common = common[common.label_m == common.label_c]
    d2, lo2, hi2, p2 = delong_diff_ci(common["top3_c"].values, common["top3_m"].values, common["label_m"].values)
    cr.append(dict(m=m, d=d2, lo=lo2, hi=hi2, p=p2, n=len(common)))
for fam in (mk, cr):
    ad = holm([r["p"] for r in fam])
    for r, a in zip(fam, ad):
        r["p_holm"] = float(a)
R["mask_pairs"], R["crop_pairs"] = mk, cr
R["n_crop_common"] = cr[0]["n"]
# pooled masking gain (patient bootstrap) and sign test
rng = np.random.default_rng(SEED); gains = []
S = {m: (ptab(exp_name("raw", m), "test")["top3"].values, ptab(exp_name("masked", m), "test")["top3"].values) for m in MODELS}
n = len(lab)
for _ in range(2000):
    idx = rng.integers(0, n, n)
    if len(np.unique(lab[idx])) < 2:
        continue
    gains.append(np.mean([roc_auc_score(lab[idx], S[m][1][idx]) - roc_auc_score(lab[idx], S[m][0][idx]) for m in MODELS]))
gains = np.array(gains)
mean_gain = float(np.mean([full[("masked", m)]["auc"] - full[("raw", m)]["auc"] for m in MODELS]))
R["mask_pooled"] = dict(mean=mean_gain, lo=float(np.percentile(gains, 2.5)), hi=float(np.percentile(gains, 97.5)),
                        p_boot=float(2 * min((gains <= 0).mean(), (gains >= 0).mean())),
                        n_pos=int(sum(full[("masked", m)]["auc"] > full[("raw", m)]["auc"] for m in MODELS)),
                        min=float(min(full[("masked", m)]["auc"] - full[("raw", m)]["auc"] for m in MODELS)),
                        max=float(max(full[("masked", m)]["auc"] - full[("raw", m)]["auc"] for m in MODELS)))
R["mask_pooled"]["p_sign"] = float(stats.binomtest(R["mask_pooled"]["n_pos"], 7, 0.5).pvalue)

# ------------------------------------------------------------------ 5. ablations (ConvNeXt, masked)
base = ptab("masked_clean_convnext_small", "test")
res_rows = []
for px, e in ((224, "resolution_ablation_convnext_224"), (320, "resolution_ablation_convnext_320"),
              (384, "resolution_ablation_convnext_384"), (512, "masked_clean_convnext_small")):
    t, tv = ptab(e, "test"), ptab(e, "val")
    lo, hi = boot_ci(t["top3"].values, t.label.values)
    thr = youden(tv.label.values, tv["top3"].values); op = op_point(t.label.values, t["top3"].values, thr)
    r = dict(px=px, auc=roc_auc_score(t.label, t["top3"]), lo=lo, hi=hi, val=roc_auc_score(tv.label, tv["top3"]), op=op,
             auc_max=roc_auc_score(t.label, t["max"]))
    if px != 512:
        r["d"], r["dlo"], r["dhi"], r["p"] = delong_diff_ci(t["top3"].values, base["top3"].values, t.label.values)
    res_rows.append(r)
ad = holm([r["p"] for r in res_rows if "p" in r]); k = 0
for r in res_rows:
    if "p" in r:
        r["p_holm"] = float(ad[k]); k += 1
R["res"] = res_rows
t224 = ptab("resolution_ablation_convnext_224", "test")
R["res224_vs_transformers"] = {m: float(pbp.delong_test(t224["top3"].values, ptab(exp_name("masked", m), "test")["top3"].values, lab)[4])
                               for m in ("swin_tiny", "focalnet_small")}
hu_rows = []
for nm, rng_, e in (("contrast_narrow", (100, 500), "hu_ablation_contrast_narrow_convnext"),
                    ("narrow_mediast", (-150, 350), "hu_ablation_narrow_mediast_convnext"),
                    ("vascular_tight", (0, 500), "hu_ablation_vascular_tight_convnext"),
                    ("baseline", (-100, 700), "masked_clean_convnext_small"),
                    ("very_wide", (-200, 1000), "hu_ablation_very_wide_convnext")):
    t, tv = ptab(e, "test"), ptab(e, "val")
    lo, hi = boot_ci(t["top3"].values, t.label.values)
    thr = youden(tv.label.values, tv["top3"].values); op = op_point(t.label.values, t["top3"].values, thr)
    r = dict(name=nm, lo_hu=rng_[0], hi_hu=rng_[1], ww=rng_[1] - rng_[0], auc=roc_auc_score(t.label, t["top3"]),
             lo=lo, hi=hi, val=roc_auc_score(tv.label, tv["top3"]), op=op)
    if nm != "baseline":
        r["d"], r["dlo"], r["dhi"], r["p"] = delong_diff_ci(t["top3"].values, base["top3"].values, t.label.values)
    hu_rows.append(r)
ad = holm([r["p"] for r in hu_rows if "p" in r]); k = 0
for r in hu_rows:
    if "p" in r:
        r["p_holm"] = float(ad[k]); k += 1
R["hu"] = hu_rows

# ------------------------------------------------------------------ 6. calibration (ConvNeXt + all seven), top-3 score
eps = 1e-6


def logit(p):
    p = np.clip(p, eps, 1 - eps); return np.log(p / (1 - p))


def cal_slope_int(p, y):
    z = logit(np.clip(p, 1e-3, 1 - 1e-3)).reshape(-1, 1)
    lr = LogisticRegression(penalty=None, max_iter=1000).fit(z, y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


calib = {}
for m in MODELS:
    e = exp_name("masked", m); tv, tt = ptab(e, "val"), ptab(e, "test")
    yv, yt = tv.label.values, tt.label.values
    sv, st = tv["top3"].values, tt["top3"].values
    zv, zt = logit(sv), logit(st)
    T = pbp.fit_temperature(zv, yv)
    platt = LogisticRegression(penalty=None, max_iter=1000).fit(zv.reshape(-1, 1), yv)
    a, b = float(platt.coef_[0, 0]), float(platt.intercept_[0])
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(sv, yv)
    P = {"raw": st, "temperature": 1 / (1 + np.exp(-zt / T)), "platt": 1 / (1 + np.exp(-(a * zt + b))), "isotonic": iso.predict(st)}
    naive = float(yt.mean() * (1 - yt.mean()))
    out = {"T": T, "platt_a": a, "platt_b": b, "naive_brier": naive, "auc": float(roc_auc_score(yt, st))}
    for k_, p in P.items():
        sl, ic = cal_slope_int(p, yt)
        out[k_] = dict(brier=float(brier_score_loss(yt, p)), ece=pbp.expected_calibration_error(p, yt)[0],
                       slope=sl, intercept=ic, mean=float(p.mean()), sd=float(p.std()), auc=float(roc_auc_score(yt, p)),
                       bins=pbp.expected_calibration_error(p, yt)[1])
    calib[m] = out
    if m == "convnext_small":
        rng = np.random.default_rng(SEED); cis = {k_: {"brier": [], "ece": []} for k_ in P}
        for _ in range(B):
            idx = rng.integers(0, len(yt), len(yt))
            if len(np.unique(yt[idx])) < 2:
                continue
            for k_, p in P.items():
                cis[k_]["brier"].append(brier_score_loss(yt[idx], p[idx]))
                cis[k_]["ece"].append(pbp.expected_calibration_error(p[idx], yt[idx])[0])
        for k_ in P:
            for q in ("brier", "ece"):
                out[k_][q + "_ci"] = [float(np.percentile(cis[k_][q], 2.5)), float(np.percentile(cis[k_][q], 97.5))]
        out["score_vs_nslices_r"] = float(np.corrcoef(zt, tt.n.values)[0, 1])
        out["score_vs_nslices_spearman"] = float(stats.spearmanr(st, tt.n.values)[0])
        out["prevalence_test"] = float(yt.mean())
        out["n_ge_09"] = int((st >= 0.9).sum()); out["frac_pos_ge_09"] = float(yt[st >= 0.9].mean()); out["mean_score_ge_09"] = float(st[st >= 0.9].mean())
        m8 = (st >= 0.8) & (st < 0.9)
        out["n_08_09"] = int(m8.sum()); out["frac_pos_08_09"] = float(yt[m8].mean()) if m8.sum() else None
        out["mean_score_08_09"] = float(st[m8].mean()) if m8.sum() else None
        out["frac_neg_ge_05"] = float((st[yt == 0] >= 0.5).mean())
        out["test_scores"] = st.tolist(); out["test_labels"] = yt.tolist(); out["test_n"] = tt.n.tolist()
        out["P"] = {k_: v.tolist() for k_, v in P.items()}
R["calib"] = {m: {k: v for k, v in d.items() if k not in ("test_scores", "test_labels", "test_n", "P")} for m, d in calib.items()}
# max-rule calibration (secondary), ConvNeXt only
tv, tt = ptab("masked_clean_convnext_small", "val"), ptab("masked_clean_convnext_small", "test")
R["calib_max_convnext"] = dict(brier=float(brier_score_loss(tt.label, tt["max"])),
                               ece=pbp.expected_calibration_error(tt["max"].values, tt.label.values)[0])

# slice-level ConvNeXt (val-derived slice threshold) for external
ts_v = ptab("masked_clean_convnext_small", "val")
thr_s = youden(ts_v.attrs["slice_y"], ts_v.attrs["slice_p"])
thr_p = youden(ts_v.label.values, ts_v["top3"].values)
R["thr_val_patient_top3_convnext"] = thr_p; R["thr_val_slice_convnext"] = thr_s
ttest = ptab("masked_clean_convnext_small", "test")
R["thr_test_patient_top3_convnext_old"] = youden(ttest.label.values, ttest["top3"].values)
R["test_op_val_thr_convnext"] = op_point(ttest.label.values, ttest["top3"].values, thr_p)
R["test_op_val_thr_convnext_ci"] = {"sens": wilson(R["test_op_val_thr_convnext"]["tp"], R["test_op_val_thr_convnext"]["tp"] + R["test_op_val_thr_convnext"]["fn"]),
                                    "spec": wilson(R["test_op_val_thr_convnext"]["tn"], R["test_op_val_thr_convnext"]["tn"] + R["test_op_val_thr_convnext"]["fp"])}
R["test_slice_op_val_thr_convnext"] = op_point(ttest.attrs["slice_y"], ttest.attrs["slice_p"], thr_s)

# ------------------------------------------------------------------ 7. external (stored ConvNeXt predictions)
ed = pd.read_csv(os.path.join(AC, "results", "external_validation", "slice_level_predictions.csv"), dtype={"patient_id": str})
ep = pd.read_csv(os.path.join(AC, "results", "external_validation", "patient_level_predictions.csv"), dtype={"patient_id": str})


def clustered_boot_auc(d, B=B, seed=SEED):
    rng = np.random.default_rng(seed)
    groups = {k: (g.has_emboli.values, g.prob.values) for k, g in d.groupby(["dataset", "patient_id"])}
    keys = list(groups); aucs = []
    for _ in range(B):
        ch = rng.integers(0, len(keys), len(keys))
        y = np.concatenate([groups[keys[i]][0] for i in ch]); p = np.concatenate([groups[keys[i]][1] for i in ch])
        if len(np.unique(y)) > 1:
            aucs.append(roc_auc_score(y, p))
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


ext = {}
for key, sub in (("FUMPE", ed[ed.dataset == "FUMPE"]), ("CADPE", ed[ed.dataset == "CADPE"]), ("Combined", ed)):
    lo, hi = clustered_boot_auc(sub)
    op = op_point(sub.has_emboli.values, sub.prob.values, thr_s)
    ext[f"{key}_slice"] = dict(n=len(sub), pos=int(sub.has_emboli.sum()), neg=int((sub.has_emboli == 0).sum()),
                               auc=float(roc_auc_score(sub.has_emboli, sub.prob)), lo=lo, hi=hi, op=op)
for key, sub in (("FUMPE", ep[ep.dataset == "FUMPE"]), ("CADPE", ep[ep.dataset == "CADPE"]), ("Combined", ep)):
    y, s = sub.patient_label.values, sub.patient_score.values
    pos = s[y == 1]; tp = int((pos >= thr_p).sum()); n = len(pos)
    ext[f"{key}_patient"] = dict(n=len(sub), pos=int(y.sum()), neg=int((y == 0).sum()),
                                 auc=float(roc_auc_score(y, s)), tp=tp, sens=tp / n, sens_ci=clopper(tp, n),
                                 sens_youden_ext=op_point(y, s, youden(y, s))["sens"])
R["ext"] = ext
R["ext_combined_vs_cadpe_auc"] = [ext["Combined_slice"]["auc"], ext["CADPE_slice"]["auc"]]
# slice-resampling CI for combined (for the methods remark)
R["ext_slice_resample_ci"] = list(boot_ci(ed.prob.values, ed.has_emboli.values))

for m in MODELS:
    t = ptab(exp_name("masked", m), "test"); fpr, tpr, _ = roc_curve(t.label, t["top3"])
    ix = np.unique(np.linspace(0, len(fpr) - 1, 80).astype(int))
    NL = chr(10)
    open(os.path.join(DAT, f"roc_masked_{m}.dat"), "w").write("fpr tpr" + NL + NL.join(f"{fpr[i]:.5f} {tpr[i]:.5f}" for i in ix) + NL)
ext_roc = {}
for key, sub in (("FUMPE", ed[ed.dataset == "FUMPE"]), ("CADPE", ed[ed.dataset == "CADPE"]), ("Combined", ed)):
    fpr, tpr, _ = roc_curve(sub.has_emboli, sub.prob); ix = np.unique(np.linspace(0, len(fpr) - 1, 400).astype(int))
    ext_roc[key] = (fpr[ix], tpr[ix])
json.dump(R, open(os.path.join(AC, "s1_results.json"), "w"), indent=1, default=float)
json.dump({m: {k: v for k, v in d.items() if k in ("test_scores", "test_labels", "test_n", "P")} for m, d in calib.items() if m == "convnext_small"},
          open(os.path.join(AC, "s1_calib_convnext_scores.json"), "w"))
pd.to_pickle({"full": full, "calib": calib, "res": res_rows, "hu": hu_rows, "dl": dl, "mk": mk, "cr": cr, "ext": ext, "R": R, "ext_roc": ext_roc},
             os.path.join(AC, "s1_objects.pkl"))
print("STATS DONE")
