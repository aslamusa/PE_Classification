# From the paper to the code

Which script produced which part of the manuscript, in the order in which they are run. Stage scripts are in `scripts/`; they run the stages of `src/pe_benchmark_pipeline.py`. Wrappers and analysis scripts are in `src/experiments/` and `src/analysis/`.

## A. Data preparation

| Paper | Script | Output |
|---|---|---|
| Lung masking (convex hull of the lung segmentation) | `scripts/01_lung_masking.py` | `RSNA_lung_masked_nifti/<study>/<series>/volume_convex_masked.nii.gz` |
| Patient-level split, central 90 % slice table | `scripts/02_make_patient_split.py` | `OUTPUT/splits/hasta_split.csv`, `zpos_mapping.csv` (= `data/cohort/patient_split.csv`, `slice_table.csv.gz`) |
| Slice caches (masked, raw, cropped) | `scripts/03_cache_masked_slices.py`, `03_cache_dicom_slices.py`, `03_crop320.py` | `OUTPUT/npy_*_slices/` |

## B. Training

| Paper | Script | Output |
|---|---|---|
| Benchmark: seven architectures, raw / masked / masked + crop | `scripts/04_train.py` (one pair) or `04_train_all.py` (all 21), then `04_summarize.py` | `OUTPUT/results/<dataset>_<model>/`, `OUTPUT/checkpoints/` |
| Input size and HU-window ablations | `scripts/06_ablation_resolution.py`, `06_ablation_hu_window.py` | `resolution_ablation_convnext_<size>`, `hu_ablation_<window>_convnext` |
| Leakage experiment (slice-level vs patient-level split) | `scripts/08_leakage_experiment.py` | `OUTPUT/results/leakage_experiment/`, `leakage_efficientnet_b0_slice_split` (and `leakage_efficientnet_b0_patient_split` unless `dicom_clean_efficientnet_b0` exists) |
| Swin-Tiny and FocalNet-Small at 512 px, masked and raw | `src/experiments/pe_transformer_512.py train --model swin_tiny_512 [--dataset dicom_clean]` (same for `focalnet_small_512`) | `masked_clean_<model>_512`, `dicom_clean_<model>_512` |
| Run-to-run variation (ConvNeXt-Small, masked, seeds 1, 2, 3) | `src/experiments/pe_convnext_seeds.py --seeds 1 2 3` | `masked_clean_convnext_small_seed<N>` |

`pe_transformer_512.py` and `pe_convnext_seeds.py` import the pipeline unchanged and only change the model definition (512 px) or the random seed. Everything else (split, loss, sampler, optimiser, schedule, early stopping, HU window) is identical to the benchmark. The benchmark runs use the fixed seed 42.

## C. Statistics, calibration, interpretability (inference only)

These scripts read the checkpoints and write to `OUTPUT/analiz_cache/` (see "Folder layout" in the README). Run them in this order.

| Step | Script | What it does |
|---|---|---|
| 1 | `src/analysis/analysis_s1_logits.py [--groups masked dicom crop]` | Float32 slice logits of all benchmark, resolution and HU-ablation checkpoints on the validation and test sets |
| 2 | `src/analysis/analysis_s1_logits_512.py`, `analysis_s1_logits_raw512.py` | The same for the 512-px transformers (masked and raw) |
| 3 | `src/analysis/analysis_s1_stats.py` | Patient scores (top-3 mean; maximum as secondary rule), bootstrap CIs (1,000 resamples, seed 42), paired DeLong tests with Holm correction, validation-based thresholds, temperature / Platt / isotonic calibration, external-validation statistics for ConvNeXt-Small |
| 4 | `src/analysis/analysis_s1_stats_512.py` | The same for the 512-px transformers |
| 5 | `src/analysis/analysis_s1_stats_raw512.py` | Raw 512-px transformers, the masking effect over all nine configurations (paired DeLong, Holm, pooled gain, sign test) and the ConvNeXt-Small seed repeats |
| 6 | `src/analysis/analysis_s1_tables.py` | Writes the LaTeX table fragments, data files, macros and the calibration and external-ROC figures to `$PE_PAPER_DIR` (default `<BASE>/paper_fragments`) |
| 7 | `src/analysis/analysis_s1_gradcam.py` | Grad-CAM figures with the validation-derived threshold |
| 8 | `src/analysis/analysis_s1_efficiency_v2.py` | Parameters, GFLOPs, latency (median, IQR, P5, P95 of 600 single-image runs in three interleaved sessions) and throughput. `analysis_s1_efficiency.py` is the earlier single-session version |
| – | `scripts/05_*.py` | The pipeline's own statistics stages (`cache-logits`, `delong`, `calibration`, `calib-diagnosis`, `efficiency`). They use maximum aggregation by default; the manuscript numbers come from the analysis scripts above |

## D. External validation (FUMPE, CAD-PE)

| Step | Script |
|---|---|
| Inference with masked ConvNeXt-Small | `scripts/07_external_validation.py` |
| Inference with the 512-px transformers | `src/experiments/external_validation_512.py` |
| Statistics (thresholds fixed on the RSNA validation set, patient-clustered bootstrap, Clopper–Pearson) | `analysis_s1_stats.py` (ConvNeXt-Small) and `src/analysis/analysis_ext512_stats.py` (512-px transformers) |

`src/experiments/pe_transformer_512_analysis.py` is an earlier analysis of the 512-px transformer runs from the saved patient scores; the numbers of the manuscript come from `analysis_s1_stats_512.py`.

## What is not reproduced by these scripts

* The final table layout and the text of the manuscript. `analysis_s1_tables.py` writes the numbers as LaTeX fragments; the tables of the paper were assembled from them by hand for the journal template.
* The literature-review table.
* The vessel-masked, cascade, dual-stream and 3-D experiments that exist in the author's working folder are exploratory work that is **not** part of the paper and not part of this repository.
