"""
Builds the manuscript fragments from s1_objects.pkl (written by analysis_s1_stats.py):
tables_s1/*.tex, data_s1/*.dat, numbers_s1.tex (\\N... macros), figures (calibration, external ROC).
"""
import os, sys, json
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

BASE = os.environ.get("PE_BASE_DIR", os.getcwd())   # folder that contains OUTPUT/ (set PE_BASE_DIR or cd into it)
AC = os.path.join(BASE, "OUTPUT", "analiz_cache")
PAPER = os.environ.get("PE_PAPER_DIR", os.path.join(BASE, "paper_fragments"))   # output folder for LaTeX/data fragments
TAB, DAT, FIG = os.path.join(PAPER, "tables_s1"), os.path.join(PAPER, "data_s1"), os.path.join(PAPER, "figures")
O = pd.read_pickle(os.path.join(AC, "s1_objects.pkl"))
full, calib, res, hu, dl, mk, cr, ext, R = O["full"], O["calib"], O["res"], O["hu"], O["dl"], O["mk"], O["cr"], O["ext"], O["R"]
MODELS = ["efficientnet_b0", "resnet50", "densenet121", "efficientnetv2_s", "swin_tiny", "focalnet_small", "convnext_small"]
NAMES = {"efficientnet_b0": "EfficientNet-B0", "resnet50": "ResNet-50", "densenet121": "DenseNet-121",
         "efficientnetv2_s": "EfficientNetV2-S", "swin_tiny": "Swin-Tiny", "focalnet_small": "FocalNet-Small",
         "convnext_small": "ConvNeXt-Small"}
VAR = [("raw", "Raw"), ("masked", "Masked"), ("crop", "Masked-crop")]
bestmodel = {v: max(MODELS, key=lambda m: full[(v, m)]["auc"]) for v, _ in VAR}


def w(name, txt):
    open(os.path.join(TAB, name), "w", encoding="utf-8").write(txt)


def f4(x): return f"{x:.4f}"
def f3(x): return f"{x:.3f}"
def sg(x, n=4):
    return ("+" if x >= 0 else "$-$") + f"{abs(x):.{n}f}"
def pp(p): return "$<$0.001" if p < 0.001 else f"{p:.3f}"
def bold(s, c): return f"\\textbf{{{s}}}" if c else s


# ---- tab_bench
L = ["\\begin{table}[!htbp]\\centering\\small",
     "\\caption{Patient-level test AUC (top-3 mean score) of each architecture and preprocessing variant on the RSNA test set.}\\label{tab:bench}",
     "\\begin{tabular}{lccc}\\toprule", "Model & raw (512) & masked (512) & masked-crop (320)\\\\\\midrule"]
for m in MODELS:
    L.append(NAMES[m] + " & " + " & ".join(bold(f4(full[(v, m)]["auc"]), bestmodel[v] == m) for v, _ in VAR) + "\\\\")
L += ["\\bottomrule\\end{tabular}", "\\end{table}", ""]
w("tab_bench.tex", "\n".join(L))

# ---- tab_s_ci
L = ["\\begin{table}[!htbp]\\centering\\small",
     "\\caption{AUC with 95\\% bootstrap CI for all 21 configurations (top-3 mean score).}\\label{tab:s_ci}",
     "\\setlength{\\tabcolsep}{3pt}\\begin{tabular}{lccc}\\toprule Model & Raw & Masked & Masked-crop\\\\\\midrule"]
for m in MODELS:
    cells = []
    for v, _ in VAR:
        d = full[(v, m)]
        cells.append(bold(f"{d['auc']:.4f} [{d['lo']:.3f}, {d['hi']:.3f}]", bestmodel[v] == m))
    L.append(NAMES[m] + " & " + " & ".join(cells) + "\\\\")
L += ["\\bottomrule\\end{tabular}", "\\end{table}", ""]
w("tab_s_ci.tex", "\n".join(L))

# ---- tab_agg (secondary rules)
L = ["\\begin{table}[!htbp]\\centering\\small",
     "\\caption{Patient-level test AUC with maximum and top-5 mean aggregation (secondary rules).}\\label{tab:agg}",
     "\\setlength{\\tabcolsep}{4pt}\\begin{tabular}{lcccccc}\\toprule",
     " & \\multicolumn{3}{c}{Maximum} & \\multicolumn{3}{c}{Top-5 mean}\\\\\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
     "Model & Raw & Masked & Crop & Raw & Masked & Crop\\\\\\midrule"]
bmax = {v: max(MODELS, key=lambda m: full[(v, m)]["auc_max"]) for v, _ in VAR}
b5 = {v: max(MODELS, key=lambda m: full[(v, m)]["auc_top5"]) for v, _ in VAR}
for m in MODELS:
    c = [bold(f4(full[(v, m)]["auc_max"]), bmax[v] == m) for v, _ in VAR] + [bold(f4(full[(v, m)]["auc_top5"]), b5[v] == m) for v, _ in VAR]
    L.append(NAMES[m] + " & " + " & ".join(c) + "\\\\")
L += ["\\bottomrule\\end{tabular}", "\\end{table}", ""]
w("tab_agg.tex", "\n".join(L))
R["best_by_max"], R["best_by_top5"] = bmax, b5

# ---- tab_s_full  (train time from summary.json; B0 not logged)
import glob
def train_h(var, m):
    e = {"raw": "dicom_clean", "masked": "masked_clean", "crop": "masked_crop320"}[var] + "_" + m
    e = {"dicom_clean_efficientnet_b0": "dicom_efficientnet_b0", "masked_clean_efficientnet_b0": "masked_efficientnet_b0"}.get(e, e)
    sf = os.path.join(AC, "results", e, "summary.json")
    sj = json.load(open(sf)) if os.path.exists(sf) else {}
    return sj.get("total_train_min"), sj.get("best_epoch")
L = ["\\begin{table}[!htbp]\\centering\\scriptsize",
     "\\caption{Patient-level test metrics of all trained configurations. Sensitivity, specificity, precision and F1 use the threshold of the validation set (top-3 mean score).}\\label{tab:s_full}",
     "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{llcccccccccc}\\toprule",
     "Variant & Model & AUC & Sens. & Spec. & Prec. & F1 & Val. AUC & Best ep. & Slice AUC & Train (h)\\\\\\midrule"]
for vi, (v, vn) in enumerate(VAR):
    for m in MODELS:
        d = full[(v, m)]; tm, be = train_h(v, m)
        th = f"{tm/60:.1f}" if tm else "n.r."
        L.append(f"{vn} & {NAMES[m]} & {f4(d['auc'])} & {f3(d['op']['sens'])} & {f3(d['op']['spec'])} & {f3(d['op']['prec'])} & {f3(d['op']['f1'])} & {f4(d['val_auc'])} & {be if be is not None else '--'} & {f4(d['slice_auc'])} & {th}\\\\")
    if vi < 2:
        L.append("\\midrule")
L += ["\\bottomrule\\end{tabular}", "\\par\\smallskip\\noindent\\scriptsize n.r.: training time not recorded.", "\\end{table}", ""]
w("tab_s_full.tex", "\n".join(L))

# ---- tab_s_prep
L = ["\\begin{table}[!htbp]\\centering\\small",
     "\\caption{AUC difference from lung masking and from masking plus cropping, relative to raw images (top-3 mean score).}\\label{tab:s_prep}",
     "\\begin{tabular}{lcc}\\toprule Model & Masked $-$ raw & Crop $-$ raw\\\\\\midrule"]
for m in MODELS:
    L.append(f"{NAMES[m]} & {sg(full[('masked', m)]['auc'] - full[('raw', m)]['auc'])} & {sg(full[('crop', m)]['auc'] - full[('raw', m)]['auc'])}\\\\")
L += ["\\bottomrule\\end{tabular}", "\\end{table}", ""]
w("tab_s_prep.tex", "\n".join(L))


def paired_tab(name, cap, lab, rows):
    L = ["\\begin{table}[!htbp]\\centering\\small", f"\\caption{{{cap}}}\\label{{{lab}}}",
         "\\begin{tabular}{lccc}\\toprule", "Model & $\\Delta$AUC [95\\% CI] & $p$ & $p_{\\mathrm{Holm}}$\\\\\\midrule"]
    for r in rows:
        L.append(f"{NAMES[r['m']]} & {sg(r['d'])} [{sg(r['lo'], 3)}, {sg(r['hi'], 3)}] & {pp(r['p'])} & {pp(r['p_holm'])}\\\\")
    L += ["\\bottomrule\\end{tabular}", "\\end{table}", ""]
    w(name, "\n".join(L))


paired_tab("tab_paired_mask.tex", "Paired DeLong test of lung masking (masked versus raw, top-3 mean score).", "tab:paired_mask", mk)
paired_tab("tab_paired_crop.tex", "Paired DeLong test of cropping (masked-crop versus masked, top-3 mean score).", "tab:paired_crop", cr)

# ---- tab_delong (matrix) and tab_s_delong (list)
order = sorted(MODELS, key=lambda m: -full[("masked", m)]["auc"])
pm = {}
for _, r in dl.iterrows():
    pm[(r.a, r.b)] = r.p; pm[(r.b, r.a)] = r.p
L = ["\\begin{table}[!htbp]\\centering\\small",
     "\\caption{Test AUC (top-3 mean score) with 95\\% bootstrap CI and pairwise DeLong $p$-values (unadjusted) of the seven masked models.}\\label{tab:delong}",
     "\\setlength{\\tabcolsep}{3.5pt}\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{llcccccccc}\\toprule",
     "\\# & Model & AUC [95\\% CI] & 1 & 2 & 3 & 4 & 5 & 6 & 7\\\\\\midrule"]
for i, a in enumerate(order):
    d = full[("masked", a)]
    cells = ["" for _ in range(7)]
    for j, b in enumerate(order):
        if j == i: cells[j] = "--"
        elif j > i: cells[j] = pp(pm[(a, b)])
    L.append(f"{i+1} & {NAMES[a]} & {d['auc']:.4f} [{d['lo']:.4f}, {d['hi']:.4f}] & " + " & ".join(cells) + "\\\\")
L += ["\\bottomrule\\end{tabular}}", "\\end{table}", ""]
w("tab_delong.tex", "\n".join(L))
L = ["\\begin{table}[!htbp]\\centering\\scriptsize", "\\caption{All 21 pairwise DeLong comparisons with Holm-adjusted $p$-values (masked models, top-3 mean score).}\\label{tab:s_delong}",
     "\\begin{tabular}{llccc}\\toprule", "Model A & Model B & $\\Delta$AUC (A $-$ B) & $p$ & $p_{\\mathrm{Holm}}$\\\\\\midrule"]
for _, r in dl.sort_values("p").iterrows():
    L.append(f"{NAMES[r.a]} & {NAMES[r.b]} & {sg(r['diff'])} & {pp(r.p)} & {pp(r.p_holm)}\\\\")
L += ["\\bottomrule\\end{tabular}", "\\end{table}", ""]
w("tab_s_delong.tex", "\n".join(L))

# ---- tab_res
L = ["\\begin{table}[!htbp]\\centering\\small", "\\caption{Effect of input resolution (ConvNeXt-Small, masked; top-3 mean score; operating point at the validation threshold).}\\label{tab:res}",
     "\\setlength{\\tabcolsep}{3.5pt}\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{rcccccccccc}\\toprule",
     "Resolution & AUC & 95\\% CI & $\\Delta$AUC & $p$ & $p_{\\mathrm{Holm}}$ & Val. AUC & Sens. & Spec. & F1 & AUC (max)\\\\\\midrule"]
for r in res:
    dd = (sg(r["d"]), pp(r["p"]), pp(r["p_holm"])) if "d" in r else ("--", "--", "--")
    L.append(f"{r['px']}$\\times${r['px']} & {f4(r['auc'])} & [{r['lo']:.3f}, {r['hi']:.3f}] & {dd[0]} & {dd[1]} & {dd[2]} & {f4(r['val'])} & {f3(r['op']['sens'])} & {f3(r['op']['spec'])} & {f3(r['op']['f1'])} & {f4(r['auc_max'])}\\\\")
L += ["\\bottomrule\\end{tabular}}", "\\end{table}", ""]
w("tab_res.tex", "\n".join(L))
# ---- tab_hu
L = ["\\begin{table}[!htbp]\\centering\\small", "\\caption{Effect of the HU window (ConvNeXt-Small, masked, 512 px; top-3 mean score; operating point at the validation threshold).}\\label{tab:hu}",
     "\\setlength{\\tabcolsep}{3.5pt}\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{lccccccccc}\\toprule",
     "HU range & WW & AUC & 95\\% CI & $p$ & $p_{\\mathrm{Holm}}$ & Val. AUC & Sens. & Spec. & F1\\\\\\midrule"]
for r in hu:
    p_, ph = (pp(r["p"]), pp(r["p_holm"])) if "p" in r else ("--", "--")
    L.append(f"$[{r['lo_hu']}, {r['hi_hu']}]$ & {r['ww']} & {bold(f4(r['auc']), r['name']=='baseline')} & [{r['lo']:.3f}, {r['hi']:.3f}] & {p_} & {ph} & {f4(r['val'])} & {f3(r['op']['sens'])} & {f3(r['op']['spec'])} & {f3(r['op']['f1'])}\\\\")
L += ["\\bottomrule\\end{tabular}}", "\\end{table}", ""]
w("tab_hu.tex", "\n".join(L))
open(os.path.join(DAT, "res_auc.dat"), "w").write("px auc\n" + "\n".join(f"{r['px']} {r['auc']:.4f}" for r in res) + "\n")
open(os.path.join(DAT, "hu_auc.dat"), "w").write("ww auc\n" + "\n".join(f"{r['ww']} {r['auc']:.4f}" for r in hu) + "\n")

# ---- bench.dat with bootstrap half-widths
rows = ["idx model dicom masked crop edicom emasked ecrop"]
for i, m in enumerate(MODELS, 1):
    a = [full[(v, m)] for v, _ in VAR]
    rows.append(f"{i} {m} " + " ".join(f"{x['auc']:.4f}" for x in a) + " " + " ".join(f"{(x['hi']-x['lo'])/2:.4f}" for x in a))
open(os.path.join(DAT, "bench.dat"), "w").write("\n".join(rows) + "\n")

# ---- tab_calib (seven models) and calibration parameters
ext_roc = O["ext_roc"]
M4 = ["raw", "temperature", "platt", "isotonic"]
L = ["\\begin{table}[!htbp]\\centering\\small",
     "\\caption{Calibration of patient-level scores (top-3 mean) on the RSNA test set: raw scores and three recalibration methods fitted on the validation set.}\\label{tab:calib}",
     "\\setlength{\\tabcolsep}{3pt}\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{lccccccccc}\\toprule",
     " & & \\multicolumn{4}{c}{Brier score} & \\multicolumn{4}{c}{ECE}\\\\\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}",
     "Model & AUC & Raw & Temp. & Platt & Isot. & Raw & Temp. & Platt & Isot.\\\\\\midrule"]
for m in sorted(MODELS, key=lambda m: -full[("masked", m)]["auc"]):
    c = calib[m]
    L.append(f"{NAMES[m]} & {f4(full[('masked', m)]['auc'])} & " + " & ".join(f3(c[k]['brier']) for k in M4) + " & " + " & ".join(f3(c[k]['ece']) for k in M4) + "\\\\")
L += ["\\bottomrule\\end{tabular}}", "\\end{table}", ""]
w("tab_calib.tex", "\n".join(L))
L = ["\\begin{table}[!htbp]\\centering\\small",
     "\\caption{Calibration slope and intercept of the raw and recalibrated patient scores on the test set (ideal: slope 1, intercept 0), and the fitted parameters (temperature $T$; Platt slope $a$ and intercept $b$ on the logit).}\\label{tab:calib_par}",
     "\\setlength{\\tabcolsep}{3pt}\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{lccccccccc}\\toprule",
     " & \\multicolumn{2}{c}{Raw} & \\multicolumn{2}{c}{Temp.} & \\multicolumn{2}{c}{Platt} & \\multicolumn{3}{c}{Fitted}\\\\\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-10}",
     "Model & Slope & Int. & Slope & Int. & Slope & Int. & $T$ & $a$ & $b$\\\\\\midrule"]
for m in sorted(MODELS, key=lambda m: -full[("masked", m)]["auc"]):
    c = calib[m]
    L.append(f"{NAMES[m]} & " + " & ".join(f"{c[k]['slope']:.2f} & {c[k]['intercept']:.2f}" for k in ("raw", "temperature", "platt")) + f" & {c['T']:.2f} & {c['platt_a']:.2f} & {c['platt_b']:.2f}\\\\")
L += ["\\bottomrule\\end{tabular}}", "\\end{table}", ""]
w("tab_calib_par.tex", "\n".join(L))

# ---- tab_ext (slice rows + patient sensitivity)
L = ["\\begin{table}[!htbp]\\centering\\small",
     "\\caption{External validation of ConvNeXt-Small on FUMPE and CAD-PE at the thresholds fixed on the RSNA validation set. Slice-level intervals are patient-clustered bootstrap intervals; patient-level sensitivity has exact Clopper--Pearson intervals.}\\label{tab:ext}",
     "\\setlength{\\tabcolsep}{3.5pt}\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{llrrrccc}\\toprule",
     "Cohort & Level & $N$ & Pos. & Neg. & AUC [95\\% CI] & Sens. [95\\% CI] & Spec.\\\\\\midrule"]
disp = {"FUMPE": "FUMPE", "CADPE": "CAD-PE", "Combined": "Combined"}
for k in ("FUMPE", "CADPE", "Combined"):
    d = ext[f"{k}_slice"]; o = d["op"]
    L.append(f"{disp[k]} & Slice & {d['n']} & {d['pos']} & {d['neg']} & {f4(d['auc'])} [{d['lo']:.3f}, {d['hi']:.3f}] & {f3(o['sens'])} & {f3(o['spec'])}\\\\")
L.append("\\midrule")
for k in ("FUMPE", "CADPE", "Combined"):
    d = ext[f"{k}_patient"]
    L.append(f"{disp[k]} & Patient & {d['n']} & {d['pos']} & {d['neg']} & -- & {f3(d['sens'])} ({d['tp']}/{d['pos']}) [{d['sens_ci'][0]:.3f}, {d['sens_ci'][1]:.3f}] & --\\\\")
L += ["\\bottomrule\\end{tabular}}", "\\end{table}", ""]
w("tab_ext.tex", "\n".join(L))

# ---- figures: external ROC (slice level only)
colr = {"FUMPE": "#C0392B", "CADPE": "#2471A3", "Combined": "#1E8449"}
fig, ax = plt.subplots(figsize=(6.2, 5.4))
for k in ("FUMPE", "CADPE", "Combined"):
    d = ext[f"{k}_slice"]; fpr, tpr = ext_roc[k]
    ax.plot(fpr, tpr, color=colr[k], lw=2, label=f"{disp[k]}: AUC {d['auc']:.3f} (95% CI {d['lo']:.3f}-{d['hi']:.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Chance")
ax.set(xlabel="1 - Specificity", ylabel="Sensitivity", xlim=(0, 1), ylim=(0, 1.02)); ax.grid(alpha=.3); ax.legend(loc="lower right", fontsize=8.5)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "external_roc_slice.png"), dpi=300); plt.close(fig)

# ---- figures: calibration overview and score distribution (ConvNeXt-Small)
sc = json.load(open(os.path.join(AC, "s1_calib_convnext_scores.json")))["convnext_small"]
yt, st, nn = np.array(sc["test_labels"]), np.array(sc["test_scores"]), np.array(sc["test_n"])
c = calib["convnext_small"]
fig, ax = plt.subplots(2, 3, figsize=(15, 8.6))
titles = {"raw": "(a) Raw", "temperature": "(b) Temperature scaling", "platt": "(c) Platt scaling", "isotonic": "(d) Isotonic regression"}
for a, k in zip([ax[0, 0], ax[0, 1], ax[1, 0], ax[1, 1]], M4):
    bins = c[k]["bins"]
    conf = [b["conf"] for b in bins if b["conf"] is not None]; acc = [b["acc"] for b in bins if b["acc"] is not None]
    a.plot([0, 1], [0, 1], "k--", lw=1); a.bar(conf, acc, width=0.06, alpha=.75, color="#2980B9", edgecolor="black")
    a.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted probability", ylabel="Observed share of PE+ patients",
          title=f"{titles[k]} (ECE {c[k]['ece']:.3f})"); a.grid(alpha=.3)
lbl = ["Raw", "Temp.", "Platt", "Isot."]
for a, q, nm, ref in ((ax[0, 2], "ece", "ECE", None), (ax[1, 2], "brier", "Brier score", c["naive_brier"])):
    v = [c[k][q] for k in M4]; lo = [c[k][q + "_ci"][0] for k in M4]; hi = [c[k][q + "_ci"][1] for k in M4]
    a.bar(lbl, v, color=["#C0392B", "#E67E22", "#27AE60", "#2471A3"], yerr=[np.array(v) - lo, np.array(hi) - np.array(v)], capsize=3)
    if ref:
        a.axhline(ref, ls="--", color="k", lw=1)
    a.set_ylabel(nm); a.grid(alpha=.3, axis="y"); a.set_title(("(e) " if q == "ece" else "(f) ") + nm)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "calib_overview.pdf")); plt.close(fig)
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
ax[0].hist(st[yt == 0], bins=np.linspace(0, 1, 21), alpha=.65, label="PE-negative", color="#2471A3")
ax[0].hist(st[yt == 1], bins=np.linspace(0, 1, 21), alpha=.65, label="PE-positive", color="#C0392B")
ax[0].set(xlabel="Raw patient score (top-3 mean probability)", ylabel="Patients", title="(a) Score distribution"); ax[0].legend()
zt = np.log(np.clip(st, 1e-6, 1 - 1e-6) / (1 - np.clip(st, 1e-6, 1 - 1e-6)))
ax[1].scatter(nn, zt, s=8, alpha=.5, c=np.where(yt == 1, "#C0392B", "#2471A3"))
ax[1].set(xlabel="Slices per study", ylabel="Logit of patient score", title=f"(b) Score versus study length (r = {c['score_vs_nslices_r']:.2f})"); ax[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "calib_scores.pdf")); plt.close(fig)

# ---- numbers macros (only values used in the prose)
cv = full[("masked", "convnext_small")]; cc = calib["convnext_small"]; op = cv["op"]; E = ext
mp = R["mask_pooled"]
N = {
 "NConvAUC": f4(cv["auc"]), "NConvLo": f4(cv["lo"]), "NConvHi": f4(cv["hi"]),
 "NConvMaxAUC": f4(cv["auc_max"]), "NConvTopFive": f4(cv["auc_top5"]),
 "NConvSens": f3(op["sens"]), "NConvSpec": f3(op["spec"]), "NConvFOne": f3(op["f1"]),
 "NConvSliceAUC": f4(cv["slice_auc"]),
 "NThrVal": f4(R["thr_val_patient_top3_convnext"]), "NThrValSlice": f4(R["thr_val_slice_convnext"]),
 "NMaskGainMean": sg(mp["mean"], 3), "NMaskGainLo": f"{mp['lo']:.3f}", "NMaskGainHi": f"{mp['hi']:.3f}",
 "NMaskGainP": f"{mp['p_boot']:.3f}", "NMaskGainMin": sg(mp["min"], 3), "NMaskGainMax": sg(mp["max"], 3),
 "NMaskPos": str(mp["n_pos"]), "NMaskSignP": f"{mp['p_sign']:.3f}",
 "NResDrop": f"{abs(res[0]['d']):.3f}", "NResDropB": sg(res[1]["d"]), "NResDropC": sg(res[2]["d"]),
 "NResPB": pp(res[1]["p"]), "NResPC": pp(res[2]["p"]), "NResPBHolm": pp(res[1]["p_holm"]),
 "NHolmSigN": str(R["delong_holm_sig"]), "NRawSigN": str(R["delong_nominal_sig"]),
 "NBrierRaw": f3(cc["raw"]["brier"]), "NBrierTemp": f3(cc["temperature"]["brier"]), "NBrierPlatt": f3(cc["platt"]["brier"]), "NBrierIso": f3(cc["isotonic"]["brier"]),
 "NBrierNaive": f3(cc["naive_brier"]),
 "NEceRaw": f3(cc["raw"]["ece"]), "NEceTemp": f3(cc["temperature"]["ece"]), "NEcePlatt": f3(cc["platt"]["ece"]), "NEceIso": f3(cc["isotonic"]["ece"]),
 "NSlopeRaw": f"{cc['raw']['slope']:.2f}", "NIntRaw": f"{cc['raw']['intercept']:.2f}", "NTemp": f"{cc['T']:.2f}",
 "NPlattA": f"{cc['platt_a']:.2f}", "NPlattB": f"{cc['platt_b']:.2f}",
 "NMeanScore": f"{cc['raw']['mean']:.2f}", "NPrev": f"{100*cc['prevalence_test']:.0f}",
 "NScoreSliceR": f"{cc['score_vs_nslices_r']:.2f}",
 "NExtFumpeSlice": f4(E["FUMPE_slice"]["auc"]), "NExtCadpeSlice": f4(E["CADPE_slice"]["auc"]), "NExtCombSlice": f4(E["Combined_slice"]["auc"]),
 "NClusterCombLo": f3(E["Combined_slice"]["lo"]), "NClusterCombHi": f3(E["Combined_slice"]["hi"]),
 "NExtCombSliceLo": f4(R["ext_slice_resample_ci"][0]), "NExtCombSliceHi": f4(R["ext_slice_resample_ci"][1]),
 "NExtSensComb": f3(E["Combined_patient"]["sens"]), "NExtSensCombLo": f3(E["Combined_patient"]["sens_ci"][0]), "NExtSensCombHi": f3(E["Combined_patient"]["sens_ci"][1]),
 "NExtSensFumpe": f3(E["FUMPE_patient"]["sens"]), "NExtSensCadpe": f3(E["CADPE_patient"]["sens"]),
 "NLeakTestClean": "0.8342", "NLeakTestLeak": "0.9980",
}
open(os.path.join(PAPER, "numbers_s1.tex"), "w").write("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in N.items()) + "\n")
json.dump(N, open(os.path.join(AC, "s1_numbers.json"), "w"), indent=1)
print("TABLES DONE")
