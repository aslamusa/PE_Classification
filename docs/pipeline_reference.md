# Pipeline reference (`src/pe_benchmark_pipeline.py`)

This is the reference for the pipeline file that runs the data preparation, the benchmark and the pipeline's own statistics stages. In this repository the file is `src/pe_benchmark_pipeline.py`, and every stage can also be started with its own script in `scripts/` (for example `python scripts/04_train.py --base-dir BASE --model convnext_small --dataset masked_clean` instead of `python src/pe_benchmark_pipeline.py --base-dir BASE train --model convnext_small --dataset masked_clean`). Where this page writes `python pe_benchmark_pipeline.py`, use either form. The analyses of the manuscript that go beyond these stages (statistics from cached logits, the 512-px transformers, the seed repeats) are described in `paper_to_code.md`. The cohort and the preprocessing rules are described in `preprocessing.md` and `../data/README.md`.

The pipeline is split into independent, restartable **stages**. Each stage is started from the command line, reads the outputs of earlier stages from disk, and writes its own results to disk. Nothing starts automatically.

---

## 1. What the pipeline reproduces

| Manuscript item | Stage(s) |
|---|---|
| Lung masking (convex hull of the lung segmentation) | `lung-mask` |
| Patient-level split, slice table | `splits`, `npy-masked`, `npy-dicom`, `crop320` |
| Benchmark: 7 architectures x 3 preprocessing strategies | `train`, `train-all`, `summarize` |
| DeLong tests (21 pairs) and bootstrap confidence intervals | `cache-logits`, `delong` |
| Calibration (raw / temperature / isotonic) and why max-aggregation breaks it | `calibration`, `calib-diagnosis` |
| Computational efficiency (parameters, GFLOPs, latency, FPS) | `efficiency` |
| Input-resolution ablation (224 / 320 / 384 / 512) | `ablation-resolution` (512 = benchmark run) |
| HU-window ablation (5 windows) | `ablation-hu` (the default window [-100, 700] = benchmark run) |
| Grad-CAM (10 TP / 10 FP / 10 FN / 10 TN test patients) | `gradcam` |
| External validation on FUMPE and CAD-PE | `external` |
| Data-leakage experiment (patient-level vs slice-level split) | `leakage` |

The 7 models (timm names): EfficientNet-B0, ResNet-50, DenseNet-121, EfficientNetV2-S, Swin-Tiny, FocalNet-Small, ConvNeXt-Small.
The 3 preprocessing strategies: `dicom_clean` (raw DICOM, 512x512), `masked_clean` (lung-masked, 512x512), `masked_crop320` (lung-masked + bounding-box crop, 320x320).

---

## 2. Requirements

**Hardware.** A CUDA GPU is required for training and for Grad-CAM/external inference (the code falls back to the CPU only for tiny smoke tests). Disk: the slice caches (raw-HU `.npy`, one file per slice) are large; plan for several hundred GB for the full RSNA cohort. Training all 21 benchmark runs plus the ablations takes days of GPU time.

**Software.** Python >= 3.9.

```bash
pip install torch timm albumentations opencv-python numpy pandas scipy scikit-learn \
            scikit-image matplotlib tqdm nibabel pydicom
pip install lungmask      # only for the `lung-mask` stage
pip install thop          # only for the `efficiency` stage
```

Install a `torch` build that matches your CUDA version (see pytorch.org). The first training run downloads the ImageNet-pre-trained weights of each timm model, so an internet connection is needed for that step (`lung-mask` also downloads the lungmask weights on first use). The exact package versions of every run are written to its log file (`OUTPUT/logs/`). When you run `lung-mask`, also record `pip show lungmask` (the version was not pinned in the original work).

---

## 3. Data you must provide

None of the data is distributed with the code. Choose one folder, called `BASE` below (any name, any disk). Everything the pipeline creates goes to `BASE/OUTPUT/`; the inputs are expected at the default locations below unless you override them with the options in Section 4.

### 3.1 RSNA-STR Pulmonary Embolism Detection 2020 (training / validation / test)

Public dataset (Kaggle competition "RSNA STR Pulmonary Embolism Detection"). You need:

1. **DICOM files**, laid out as

   ```
   BASE/RSNA_DICOM/<StudyInstanceUID>/<SeriesInstanceUID>/<SOPInstanceUID>.dcm
   ```
2. **`train.csv`** from the competition (default location `BASE/train.csv`). It must contain at least the columns
   `StudyInstanceUID, SeriesInstanceUID, SOPInstanceUID, pe_present_on_image, qa_motion, qa_contrast, flow_artifact`.
   Restrict it to the studies you actually have on disk. The paper uses 2,486 studies (546,967 slices in the retained z-range) after removing studies flagged for motion, poor contrast or flow artefact.
3. **Original CT volumes as NIfTI**, one per series, array order `(H, W, Z)`, values in raw HU, slices ordered by increasing z (the same order as DICOM `ImagePositionPatient[2]`):

   ```
   BASE/RSNA_nifti/<StudyInstanceUID>/<SeriesInstanceUID>/volume.nii.gz
   ```

   The DICOM -> NIfTI conversion is **not** part of this code; do it beforehand with your preferred converter (rescale slope/intercept applied, so that the values are HU). The slice index used by the pipeline (`nifti_slice_idx`) is the rank of the slice after sorting the DICOM files by z-position, so the NIfTI z-axis must follow the same order.

### 3.2 External cohorts (only for the `external` stage)

FUMPE and CAD-PE CT volumes, converted beforehand to **one float32 `.npy` array per patient** of shape `(n_slices, 512, 512)` in raw HU, **already lung-masked** with the same procedure as RSNA (voxels outside the hull = -1024). Put them in

```
BASE/EXTERNAL/fumpe_region/<patient_id>.npy
BASE/EXTERNAL/cadpe_region/<patient_id>.npy
BASE/EXTERNAL/fumpe_slice_emboli.csv
BASE/EXTERNAL/cadpe_slice_emboli.csv
```

Each CSV has one row per slice with the columns `patient_id, slice_index, has_emboli, emboli_voxel` (`has_emboli` = 1 if the slice contains an annotated embolus). `patient_id` must match the `.npy` file name.

---

## 4. Running the pipeline step by step

General form (the global options come **before** the stage name):

```bash
python pe_benchmark_pipeline.py --base-dir BASE [global options] <stage> [stage options]
python pe_benchmark_pipeline.py --help          # list of stages
python pe_benchmark_pipeline.py <stage> --help  # options of one stage
```

Global options (all optional; defaults in brackets):

| Option | Meaning |
|---|---|
| `--base-dir` | Root folder; `OUTPUT/` is created below it (current directory, or `$PE_BASE_DIR`). |
| `--train-csv` | RSNA `train.csv` [`BASE/train.csv`] |
| `--dicom-root` | DICOM root [`BASE/RSNA_DICOM`] |
| `--nifti-orig-root` | Original NIfTI root. Input of `lung-mask` [`BASE/RSNA_nifti`]; in `splits` it additionally restricts the cohort to studies that have this volume (only if you pass it). |
| `--nifti-masked-root` | Lung-masked NIfTI root. Output of `lung-mask`, input of everything else [`BASE/RSNA_lung_masked_nifti`] |
| `--external-root` | External-validation folder [`BASE/EXTERNAL`] |
| `--epochs`, `--steps-per-epoch` | **Debug only**, shorten training for smoke tests. Never use for reported results. |

### Step 0 - (optional) smoke test on a handful of studies

Before spending days on GPUs, make a small `BASE_TEST` with ~20 studies (a few PE-positive, a few negative), run Steps 1-4 on it and then

```bash
python pe_benchmark_pipeline.py --base-dir BASE_TEST --epochs 1 --steps-per-epoch 20 \
       train --model efficientnet_b0 --dataset masked_clean --no-pretrained
```

If this finishes and creates `BASE_TEST/OUTPUT/results/masked_clean_efficientnet_b0/`, the installation and the data layout are correct.

### Step 1 - Lung masking (once)

```bash
python pe_benchmark_pipeline.py --base-dir BASE lung-mask
```

For every `(study, series)` in `train.csv`: lung segmentation with the pre-trained `lungmask` U-net (default model R231) -> binary mask -> **slice-wise 2-D convex hull** of the union of both lungs (it also encloses the mediastinum and the central pulmonary arteries) -> CT kept inside the hull, **-1024 HU outside** -> written to

```
BASE/RSNA_lung_masked_nifti/<study>/<series>/volume_convex_masked.nii.gz
```

Options: `--cpu` (run lungmask on the CPU), `--keep-intermediate` (also save the lung mask and the convex mask under `OUTPUT/lung_mask/`), `--max-series N` (debug). Finished series are skipped when you re-run; failures (missing file, empty mask) are listed in `OUTPUT/lung_mask/lung_mask_errors.csv`. Check the error file before continuing.

### Step 2 - Patient-level split and slice table

```bash
python pe_benchmark_pipeline.py --base-dir BASE splits
```

Removes studies flagged for motion / contrast / flow artefact, keeps studies whose masked volume exists, makes the **stratified patient-level 70/15/15 split (seed 42)**, reads the z-position of every DICOM slice, discards the outer 5 % of the z-range at each end, and writes `OUTPUT/splits/hasta_split.csv` (one row per patient; `hasta` = patient), `zpos_mapping.csv` (one row per slice) and `zpos_mapping_leaked.csv` (slice-level random split, used only by `leakage`). Reading all DICOM headers takes a while.

### Step 3 - Slice caches

```bash
python pe_benchmark_pipeline.py --base-dir BASE npy-masked   # masked NIfTI -> one raw-HU .npy per slice
python pe_benchmark_pipeline.py --base-dir BASE npy-dicom    # DICOM        -> one raw-HU .npy per slice
python pe_benchmark_pipeline.py --base-dir BASE crop320      # 10 % z-trim + lung bounding-box crop -> 320x320
```

`crop320` needs `npy-masked` first. The files are written to `OUTPUT/npy_masked_slices/`, `OUTPUT/npy_dicom_slices/`, `OUTPUT/npy_masked_slices_320/`. All stages can be resumed; existing files are skipped.

### Step 4 - Main benchmark (7 models x 3 preprocessing strategies)

One pair:

```bash
python pe_benchmark_pipeline.py --base-dir BASE train --model convnext_small --dataset masked_clean
```

All 21 pairs, then the summary tables and heat-map:

```bash
python pe_benchmark_pipeline.py --base-dir BASE train-all
python pe_benchmark_pipeline.py --base-dir BASE summarize --aggregation top3
```

Models: `efficientnet_b0 resnet50 densenet121 efficientnetv2_s swin_tiny focalnet_small convnext_small`. Datasets: `dicom_clean masked_clean masked_crop320`.
Training protocol (identical for every run): 2.5-D input `[z-1, z, z+1]`, HU window [-100, 700], focal loss (alpha 0.65, gamma 2), class-balanced sampling (2,000 steps x 32 images per epoch), AdamW, cosine schedule, at most 30 epochs, early stopping (patience 8) on the **validation patient-level AUC (top-3 aggregation)**. Learning rate 2e-5 for Swin / FocalNet / ConvNeXt and 2e-4 for the CNNs; Swin and FocalNet run at 224x224. The test set is evaluated once, with the best-validation checkpoint.

Per run (`OUTPUT/results/<dataset>_<model>/`): `summary.json`, `test_patient_scores.csv`, `roc_curve.svg`, `confusion_matrices.svg`, `training_history.svg`. Checkpoints: `OUTPUT/checkpoints/best_<dataset>_<model>.pth`. All runs are also registered in `OUTPUT/results/all_experiments.json`. `summarize` writes `OUTPUT/results/comparison/` (`benchmark_long.csv`, `benchmark_patient_auc_<agg>.csv`, `model_dataset_heatmap.svg`).

### Step 5 - Statistics, calibration, efficiency (`cache-logits`, `delong`, `calibration`, `calib-diagnosis` need the 7 `masked_clean` checkpoints; `efficiency` does not)

```bash
python pe_benchmark_pipeline.py --base-dir BASE cache-logits                  # one inference pass per model, logits cached
python pe_benchmark_pipeline.py --base-dir BASE delong --aggregation max      # 21 DeLong tests + bootstrap 95 % CIs (1,000 resamples, seed 42)
python pe_benchmark_pipeline.py --base-dir BASE calibration                   # raw / temperature / isotonic, Brier score, ECE
python pe_benchmark_pipeline.py --base-dir BASE calib-diagnosis               # slice-level vs patient-level calibration of ConvNeXt-Small
python pe_benchmark_pipeline.py --base-dir BASE efficiency                    # parameters, GFLOPs, latency, FPS
```

Outputs in `OUTPUT/results/delong_all7/`, `calibration_isotonic/`, `calibration_diagnosis/`, `efficiency/`. `calibration` and `calib-diagnosis` always use the maximum slice logit per patient.

### Step 6 - Ablations (ConvNeXt-Small, `masked_clean`)

```bash
python pe_benchmark_pipeline.py --base-dir BASE ablation-resolution --sizes 224 320 384
python pe_benchmark_pipeline.py --base-dir BASE ablation-hu
```

The 512x512 and [-100, 700] HU settings are the benchmark run itself and are not repeated. The four extra HU windows are `narrow_mediast` [-150, 350], `vascular_tight` [0, 500], `very_wide` [-200, 1000], `contrast_narrow` [100, 500]; select a subset with `--windows`. Each run writes the same files as a benchmark run into its own folder (`resolution_ablation_convnext_<size>`, `hu_ablation_<window>_convnext`).

### Step 7 - Grad-CAM and external validation (need the ConvNeXt-Small `masked_clean` checkpoint)

```bash
python pe_benchmark_pipeline.py --base-dir BASE gradcam --n-per-type 10
python pe_benchmark_pipeline.py --base-dir BASE external
```

`gradcam`: for 10 true-positive, 10 false-positive, 10 false-negative and 10 true-negative test patients, the slice with the highest predicted probability is shown with its Grad-CAM (layer `stages.3.blocks.2.conv_dw`; Youden threshold). `external`: inference only (no re-training, no re-calibration) on FUMPE and CAD-PE; **slice-level** AUC is the primary result, **patient-level** (top-3 mean) the secondary one; outputs include `external_validation_roc_en.png/.svg`.

### Step 8 - Data-leakage experiment

```bash
python pe_benchmark_pipeline.py --base-dir BASE leakage
```

Trains EfficientNet-B0 on raw DICOM slices twice - with the patient-level split and with the slice-level random split - and reports how many test patients also have slices in the training set and the resulting AUCs. The patient-level run is re-used if `dicom_clean_efficientnet_b0` already exists.

---

## 5. Output layout

```
BASE/
  RSNA_lung_masked_nifti/            created by `lung-mask`
  OUTPUT/
    lung_mask/                       error list (+ optional intermediate masks)
    splits/                          hasta_split.csv, zpos_mapping*.csv
    npy_dicom_slices/  npy_masked_slices/  npy_masked_slices_320/
    checkpoints/                     best_<experiment>.pth, history_<experiment>.csv
    results/                         one folder per experiment / analysis, all_experiments.json
    cache/                           cached logits
    logs/                            one log file per run (incl. package versions)
```

---

## 6. Reproducibility notes and known limitations

1. **Seed 42 is set everywhere, but training is not bit-wise deterministic** (cuDNN benchmark mode and bfloat16 autocast). Re-training gives AUC differences of about 0.01. The patient split itself is deterministic for the same `train.csv` and the same set of available studies.
2. **Aggregation.** `train` reports max, top-3 mean and top-5 mean aggregation of the slice probabilities (checkpoint selection uses top-3). `delong` uses max by default (`--aggregation` changes it); `calibration` and `calib-diagnosis` always use the maximum slice logit; `external` uses the top-3 mean for the patient level.
3. **Operating points** (sensitivity / specificity) use the Youden threshold computed on the evaluated set itself (test set in `train` and `gradcam`, the external cohort in `external`). They are optimistic and descriptive only; AUCs do not depend on any threshold.
4. **Grad-CAM** shows the highest-scoring slice of each selected patient; this slice is not verified against the embolus annotation.
5. **Lung masking** uses the pre-trained `lungmask` model R231 with its default settings; the package version was not pinned in the original work and masks were not checked slice by slice (empty masks are rejected and logged). The masked volume is saved with the input header; if that header stores int16, nibabel writes the float volume as scaled int16 (rounding error < 0.05 HU).
6. **External bootstrap intervals** for the slice level treat slices as independent, so they are narrower than patient-clustered intervals. The cohorts contain very few PE-negative patients; patient-level specificity is only weakly informative.
7. **Leakage stage.** The two runs reported in the manuscript were trained with the same idea before the code was unified; re-running gives the same qualitative gap (slice-level split >> patient-level split) but not necessarily identical AUC values.
8. Latency / FPS in `efficiency` depend on the GPU and driver of the machine.

---

## 7. Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `splits` keeps far fewer studies than expected | masked volumes missing: check `OUTPUT/lung_mask/lung_mask_errors.csv` and the folder layout `<root>/<study>/<series>/volume_convex_masked.nii.gz`. |
| `FileNotFoundError` for a checkpoint in `cache-logits`, `gradcam` or `external` | the required `masked_clean` checkpoint was not trained yet (Step 4). |
| `[skip] missing volume` in `external` | `<patient_id>.npy` missing in `fumpe_region/` or `cadpe_region/`. |
| `[warning] ... volume N slices vs table M` in `external` | `.npy` and label table disagree; the shorter of the two is used. |
| CUDA out of memory | lower `batch_size` in `TRAIN_CFG` (Block 1); this changes the protocol and must be reported. |
| Run interrupted | start the same command again. Slice caches, finished masked volumes and **completed** training runs are skipped; a training run that was interrupted before it finished starts again from the beginning. |
| `train-all` reports `[ERROR] <dataset>_<model>` | the traceback is in `OUTPUT/logs/ERROR_<dataset>_<model>.txt`; the remaining runs continue. Fix the cause and re-run `train-all`. |
