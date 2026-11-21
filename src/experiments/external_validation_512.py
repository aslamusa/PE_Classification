"""External validation (FUMPE, CAD-PE) of the 512-px Swin-Tiny / FocalNet-Small.
Reuses stage_external logic of pe_benchmark_pipeline.py unchanged (frozen model, HU window,
2.5D triplets, Youden threshold on the evaluated cohort, 1000x percentile bootstrap)."""
import os, sys, json, argparse
import numpy as np, pandas as pd, torch
from tqdm import tqdm
sys.argv_backup = sys.argv
import pe_transformer_512 as t512
pe = t512.pe

BASE = os.environ.get("PE_BASE_DIR", os.getcwd())   # folder that contains OUTPUT/ (set PE_BASE_DIR or cd into it)
EXT = os.path.join(BASE, "EXTERNAL")
OUT = os.path.join(BASE, "OUTPUT", "analiz_cache", "results", "external_validation_512")
pe.P = pe.Paths(BASE, external_root=EXT)
os.makedirs(OUT, exist_ok=True)
cohorts = {'FUMPE': ('fumpe_region', 'fumpe_slice_emboli.csv'),
           'CADPE': ('cadpe_region', 'cadpe_slice_emboli.csv')}
lo_hu, hi_hu = pe.DEFAULT_HU
allres = {}
for key in ('swin_tiny_512', 'focalnet_small_512'):
    model, _ = pe.load_checkpoint(key, f'masked_clean_{key}')
    def predict_volume(path, batch=32):
        vol = pe.window_hu(np.load(path).astype(np.float32), lo_hu, hi_hu)
        n = vol.shape[0]; probs = np.zeros(n, dtype=np.float32)
        for s in range(0, n, batch):
            e = min(s + batch, n)
            x = np.stack([np.stack([vol[max(0, z-1)], vol[z], vol[min(n-1, z+1)]]) for z in range(s, e)])
            with torch.no_grad():
                probs[s:e] = torch.sigmoid(model(torch.from_numpy(x).to(pe.DEVICE)).squeeze(1)).float().cpu().numpy()
        return probs
    slice_rows, patient_rows = [], []
    for cname, (folder, csv) in cohorts.items():
        lab = pd.read_csv(os.path.join(EXT, csv), dtype={'patient_id': str})
        for pid in tqdm(sorted(lab['patient_id'].unique()), desc=f"{key} {cname}", ncols=80):
            path = os.path.join(EXT, folder, f"{pid}.npy")
            if not os.path.exists(path):
                print(f"[skip] missing {path}"); continue
            probs = predict_volume(path)
            g = lab[lab['patient_id'] == pid].sort_values('slice_index')
            if len(probs) != len(g):
                print(f"[warning] {pid}: volume {len(probs)} vs table {len(g)}")
            k = min(len(probs), len(g))
            y, p = g['has_emboli'].values[:k].astype(int), probs[:k]
            slice_rows += [{'model': key, 'dataset': cname, 'patient_id': pid, 'slice_index': i,
                            'prob': float(p[i]), 'has_emboli': int(y[i])} for i in range(k)]
            patient_rows.append({'model': key, 'dataset': cname, 'patient_id': pid,
                                 'patient_score': float(np.sort(p)[::-1][:3].mean()),
                                 'patient_label': int(y.max()), 'n_slices': k})
    ds, dp = pd.DataFrame(slice_rows), pd.DataFrame(patient_rows)
    ds.to_csv(os.path.join(OUT, f'slice_level_predictions_{key}.csv'), index=False)
    dp.to_csv(os.path.join(OUT, f'patient_level_predictions_{key}.csv'), index=False)
    res = {}
    for level, d, ycol, scol in (('slice', ds, 'has_emboli', 'prob'), ('patient', dp, 'patient_label', 'patient_score')):
        for c in ('FUMPE', 'CADPE', 'Combined'):
            sub = d if c == 'Combined' else d[d['dataset'] == c]
            res[f'{c}_{level}'] = pe._ext_metrics(sub[ycol].values, sub[scol].values, f'{c}_{level}') if hasattr(pe, '_ext_metrics') else None
    allres[key] = {k: {kk: vv for kk, vv in v.items() if kk not in ('fpr', 'tpr')} for k, v in res.items()}
    del model; torch.cuda.empty_cache()
    with open(os.path.join(OUT, 'external_validation_512_results.json'), 'w') as f:
        json.dump(allres, f, indent=2, default=str)
print("DONE")
