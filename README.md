# Pulmonary embolism detection on CTPA: CNN and transformer benchmark with lung masking

Code, cohort definition and identifier lists for the paper on pulmonary embolism (PE) detection from CT pulmonary angiography with the RSNA-STR data set: seven architectures, three preprocessing variants (raw, lung-masked, lung-masked + crop), calibration, external validation on FUMPE and CAD-PE, a data-leakage experiment, and repeated runs with different seeds.

> Citation: to be added after publication.

The CT data are **not** included. They come from the public RSNA-STR Pulmonary Embolism Detection 2020 training set, FUMPE and CAD-PE. This repository contains the code, the exact list of patients and the preprocessing rules (see `docs/preprocessing.md`).

## Cohort in one table

| | Studies | PE-positive |
|---|---|---|
| RSNA-STR training set | 7,279 | – |
| Selected (first 2,638 study folders, folder order) | 2,638 | – |
| After the quality filter (motion, contrast, flow artefact) | **2,486** | 883 (35.5 %) |
| Train / validation / test (stratified by patient, seed 42) | 1,740 / 373 / 373 | 618 / 133 / 132 |
| Slices used (central 90 % of each volume) | 546,967 | – |
| External: FUMPE / CAD-PE | 35 / 91 patients | – |

The identifiers are in [`data/cohort/`](data/cohort) (see [`data/README.md`](data/README.md)): `selected_study_ids_2638.txt`, `analysed_study_ids_2486.txt`, `split_{train,val,test}_*.txt`, `patient_split.csv`, `excluded_quality_flag_152.csv`, `slice_table.csv.gz`, and the external patient lists.

## Repository layout

```
data/cohort/            patient / study identifiers, split, slice table, excluded studies
data/external/          slice-level labels of FUMPE and CAD-PE
docs/preprocessing.md   series selection, slice order, central 90 %, resampling, lung masking
docs/paper_to_code.md   which script produces which part of the paper
docs/pipeline_reference.md   options and outputs of every pipeline stage
legacy/                 original Colab cells of the lung masking (provenance)
scripts/                one script per pipeline stage (numbered in the order of use)
src/pe_benchmark_pipeline.py   the pipeline (all stages, command-line interface)
src/experiments/        512-px transformers, seed repeats, external validation at 512 px
src/analysis/           statistics, calibration, Grad-CAM, efficiency from cached logits
```

### Scripts by function

| Function | Scripts |
|---|---|
| 1. Lung masking | `scripts/01_lung_masking.py` |
| 2. Patient split and slice table | `scripts/02_make_patient_split.py` |
| 3. Slice caches | `scripts/03_cache_masked_slices.py`, `03_cache_dicom_slices.py`, `03_crop320.py` |
| 4. Benchmark training | `scripts/04_train.py`, `04_train_all.py`, `04_summarize.py` |
| 5. Pipeline statistics stages | `scripts/05_cache_logits.py`, `05_delong.py`, `05_calibration.py`, `05_calibration_diagnosis.py`, `05_efficiency.py` |
| 6. Ablations (input size, HU window) | `scripts/06_ablation_resolution.py`, `06_ablation_hu_window.py` |
| 7. Grad-CAM, external validation | `scripts/07_gradcam.py`, `07_external_validation.py` |
| 8. Leakage experiment | `scripts/08_leakage_experiment.py` |
| 9. Repeated seeds | `src/experiments/pe_convnext_seeds.py` |
| 10. 512-px transformers | `src/experiments/pe_transformer_512.py`, `external_validation_512.py` |
| 11. Statistics of the paper | `src/analysis/analysis_s1_*.py`, `analysis_ext512_stats.py` |

The stage scripts only fix the stage name; they accept the options of the pipeline (`--base-dir`, ...). For example

```bash
python scripts/04_train.py --base-dir /data/pe --model convnext_small --dataset masked_clean
```

is identical to `python src/pe_benchmark_pipeline.py --base-dir /data/pe train --model convnext_small --dataset masked_clean`. Use `--help` on any script for its options.

## Quick start

```bash
pip install -r requirements.txt     # install the torch build for your CUDA version first
```

Prepare a folder `BASE` with the inputs described in [`docs/pipeline_reference.md`](docs/pipeline_reference.md#3-data-you-must-provide) (RSNA DICOM files, `train.csv`, the original CT volumes as NIfTI, optionally the external cohorts). Then, in this order:

```bash
python scripts/01_lung_masking.py        --base-dir BASE
python scripts/02_make_patient_split.py  --base-dir BASE
python scripts/03_cache_masked_slices.py --base-dir BASE
python scripts/03_cache_dicom_slices.py  --base-dir BASE
python scripts/04_train_all.py           --base-dir BASE      # 21 runs, days of GPU time
python scripts/04_summarize.py           --base-dir BASE --aggregation top3
```

The patient split is reproducible without any imaging data: `python scripts/02_make_patient_split.py` uses only `train.csv` and the DICOM headers, and the first four steps give the identifiers of `data/cohort/patient_split.csv` (checked: 0 differences).

## Folder layout of the analysis scripts

The statistics of the paper (`src/analysis/`) were computed from cached logits in `OUTPUT/analiz_cache/`, separate from the training outputs in `OUTPUT/`. Set `PE_BASE_DIR=<BASE>` (or run from `BASE`) and arrange the files as follows:

```
BASE/OUTPUT/
  checkpoints/                  newer runs: 512-px transformers, seed repeats
  results/                      summary.json and test_patient_scores.csv of every run
  analiz_cache/
    checkpoints/                the benchmark and ablation checkpoints (best_<dataset>_<model>.pth, ...)
    cache/                      logits_<experiment>_<split>.npz (written by analysis_s1_logits*.py)
    results/<experiment>/       summary.json (cross-check only)
    results/external_validation/        output of the `external` stage (predictions CSVs)
    results/external_validation_512/    output of external_validation_512.py
```

Training writes the checkpoints of the 224-px benchmark to `OUTPUT/checkpoints/`; copy them to `OUTPUT/analiz_cache/checkpoints/` before step 1 of the analysis, and copy `OUTPUT/results/external_validation/` to `OUTPUT/analiz_cache/results/external_validation/`. Figures and LaTeX fragments go to `$PE_PAPER_DIR` (default `BASE/paper_fragments`). The order of the analysis scripts is in [`docs/paper_to_code.md`](docs/paper_to_code.md).

## Reproducibility and limits (read before running)

* **Seeds.** All benchmark runs use seed 42. ConvNeXt-Small on masked images was repeated with seeds 1, 2 and 3 on the same split (`src/experiments/pe_convnext_seeds.py`). Training is not bit-wise deterministic (cuDNN benchmark mode, bfloat16 autocast); expect AUC differences of about 0.01 between repeated runs. No other architecture was repeated.
* **Split.** One fixed patient-level split. Split-to-split variation was not measured.
* **Thresholds.** The pipeline's own stages (`train`, `gradcam`, `external`) derive Youden thresholds on the evaluated set itself; these operating points are optimistic. The manuscript uses thresholds fixed on the RSNA validation set; they are computed in `src/analysis/analysis_s1_stats.py`.
* **Patient score.** Mean of the three highest slice probabilities. The `delong` stage of the pipeline uses the maximum by default (`--aggregation`); the manuscript numbers come from the analysis scripts (top-3 mean).
* **Selection of the cohort.** The 2,638 studies are the first study folders in folder order, not a random sample, and their PE prevalence (36.3 %) is higher than that of the remaining studies (30.4 %).
* **Code kept as one file.** `src/pe_benchmark_pipeline.py` is the unmodified file that produced the results. The seed and 512-px wrappers import it and change only the seed or the model definition, so it was not split into modules; the stage scripts are thin entry points to it.
* **Efficiency numbers** were measured on a GPU that was shared with other jobs and are indicative only.

### Not included

* **DICOM to NIfTI conversion.** The original CT volumes were converted beforehand (one `volume.nii.gz` per series, array order `(H, W, Z)`, raw HU, slices ordered by increasing z). That conversion code is not part of this repository. The slice order that the pipeline assumes is described in [`docs/preprocessing.md`](docs/preprocessing.md).
* **FUMPE and CAD-PE volumes.** The external CT volumes were masked beforehand and stored as one `.npy` per patient (`n_slices × 512 × 512`, raw HU, −1024 outside the mask). The code for this step is not included; the label tables are in `data/external/`.
* **Original masking code**: the Colab notebook cells that created the masked volumes are in `legacy/` for provenance (the pipeline stage `lung-mask` is the consolidated version).
* **Exploratory work** that is not in the paper (vessel-masked, cascade, dual-stream and 3-D experiments) and the manuscript sources.

## Licence

MIT for the code and documentation (`LICENSE`). The data sets remain under the licences of their sources.
