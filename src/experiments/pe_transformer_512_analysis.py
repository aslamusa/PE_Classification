"""
Analysis of the 512-px transformer runs: patient-level AUC (max / top-3 / top-5), bootstrap CI,
paired DeLong tests (Holm-adjusted) against the 512-px CNNs and against the 224-px runs.
Reads OUTPUT/results/masked_clean_*_512/test_patient_scores.csv and the cached slice logits
(OUTPUT/analiz_cache/cache/logits_masked_clean_<model>_test.npz).  Writes
OUTPUT/results/transformer512_analysis/*.csv|json.
"""
import os, json, sys
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

BASE = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("PE_BASE_DIR", os.getcwd())
OUT = os.path.join(BASE, "OUTPUT")
CACHE = os.path.join(OUT, "analiz_cache", "cache")
RES = os.path.join(OUT, "results")
DST = os.path.join(RES, "transformer512_analysis")
os.makedirs(DST, exist_ok=True)


def agg_from_logits(npz):
    z = np.load(npz, allow_pickle=True)
    d = pd.DataFrame({"study": z["study"], "label": z["label"],
                      "p": 1.0 / (1.0 + np.exp(-z["logits"].astype(np.float64)))})
    rows = []
    for s, g in d.groupby("study"):
        ps = np.sort(g["p"].values)[::-1]
        rows.append({"study": s, "label": int(g["label"].max()), "max": ps[0],
                     "top3": ps[:3].mean(), "top5": ps[:5].mean()})
    return pd.DataFrame(rows).sort_values("study").reset_index(drop=True)


def load_scores(name):
    if name.endswith("_512"):
        d = pd.read_csv(os.path.join(RES, f"masked_clean_{name}", "test_patient_scores.csv"))
        return d.sort_values("study").reset_index(drop=True)
    return agg_from_logits(os.path.join(CACHE, f"logits_masked_clean_{name}_test.npz"))


# ---- DeLong (Sun & Fang 2014) ------------------------------------------------
def _midrank(x):
    j = np.argsort(x); z = x[j]; n = len(x); t = np.zeros(n); i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1; i = k
    out = np.empty(n); out[j] = t
    return out


def fast_delong(preds, m):          # preds: (k, n), first m are positives
    k, n = preds.shape; nn = n - m
    pos, neg = preds[:, :m], preds[:, m:]
    tx = np.array([_midrank(p) for p in pos]); ty = np.array([_midrank(p) for p in neg])
    tz = np.array([_midrank(p) for p in preds])
    aucs = tz[:, :m].sum(1) / m / nn - (m + 1.0) / 2.0 / nn
    v01 = (tz[:, :m] - tx) / nn; v10 = 1.0 - (tz[:, m:] - ty) / m
    s = np.cov(v01) / m + np.cov(v10) / nn
    return aucs, s


def delong_pair(y, a, b):
    order = np.argsort(-y, kind="stable"); y = y[order]
    m = int(y.sum())
    aucs, s = fast_delong(np.vstack([a[order], b[order]]), m)
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    diff = aucs[0] - aucs[1]
    se = np.sqrt(var)
    z = diff / se if se > 0 else 0.0
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    return aucs[0], aucs[1], diff, diff - 1.96 * se, diff + 1.96 * se, p


def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); n = len(ps); adj = np.empty(n); run = 0
    for r, i in enumerate(o):
        run = max(run, (n - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def boot_ci(y, s, n=1000, seed=42):
    rng = np.random.RandomState(seed); idx = np.arange(len(y)); vals = []
    while len(vals) < n:
        b = rng.choice(idx, len(idx), replace=True)
        if y[b].min() == y[b].max():
            continue
        vals.append(roc_auc_score(y[b], s[b]))
    return np.percentile(vals, [2.5, 97.5])


models = ["swin_tiny_512", "focalnet_small_512", "convnext_small", "efficientnetv2_s",
          "densenet121", "resnet50", "efficientnet_b0", "swin_tiny", "focalnet_small"]
S = {m: load_scores(m) for m in models}
base = S["convnext_small"]
for m in models:
    assert (S[m]["study"].values == base["study"].values).all(), m
    assert (S[m]["label"].values == base["label"].values).all(), m
y = base["label"].values.astype(int)
print("test patients", len(y), "PE+", int(y.sum()))

summ = []
for m in models:
    row = {"model": m}
    for r in ("max", "top3", "top5"):
        row[f"auc_{r}"] = roc_auc_score(y, S[m][r].values)
    for r in ("max", "top3"):
        lo, hi = boot_ci(y, S[m][r].values)
        row[f"ci_{r}"] = f"[{lo:.4f}, {hi:.4f}]"
    summ.append(row)
summ = pd.DataFrame(summ)
summ.to_csv(os.path.join(DST, "auc_summary.csv"), index=False)
print(summ.to_string(index=False))

pairs = []
for t in ("swin_tiny_512", "focalnet_small_512"):
    for o in ("convnext_small", "efficientnetv2_s", "densenet121", "resnet50"):
        pairs.append(("cnn512", t, o))
pairs += [("res", "swin_tiny_512", "swin_tiny"), ("res", "focalnet_small_512", "focalnet_small"),
          ("tf512", "swin_tiny_512", "focalnet_small_512")]

out = {}
for rule in ("top3", "max"):
    rows = []
    for fam, a, b in pairs:
        auc_a, auc_b, d, lo, hi, p = delong_pair(y, S[a][rule].values, S[b][rule].values)
        rows.append({"family": fam, "A": a, "B": b, "AUC_A": auc_a, "AUC_B": auc_b,
                     "dAUC": d, "ci_lo": lo, "ci_hi": hi, "p": p})
    df = pd.DataFrame(rows)
    df["p_holm_all"] = holm(df["p"].values)
    for fam in df["family"].unique():
        m = df["family"] == fam
        df.loc[m, "p_holm_family"] = holm(df.loc[m, "p"].values)
    df.to_csv(os.path.join(DST, f"delong_{rule}.csv"), index=False)
    out[rule] = df
    print(f"\n=== DeLong ({rule}) ===")
    print(df.round(4).to_string(index=False))
