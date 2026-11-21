# Data selection and preprocessing: exactly what the code does

This page answers three questions about the CT data: which DICOM series is used, how the slices are ordered and which of them are kept, and whether the volumes are resampled. Every statement was checked against the code (`src/pe_benchmark_pipeline.py`) and against the tables in `data/cohort/`.

## 1. Study and series selection

| Step | Rule | Where | Result |
|---|---|---|---|
| Source | RSNA-STR Pulmonary Embolism Detection 2020, public training set (`train.csv`, 1,790,594 slices) | – | 7,279 studies |
| Subset | The first 2,638 study folders, taken consecutively in folder order. The number was set by the available storage and computing resources, not by a sample-size calculation, a quality criterion or random sampling. | not in code (done when the data were downloaded) | 2,638 studies, listed in `data/cohort/selected_study_ids_2638.txt` |
| Quality filter | Remove every study with `qa_motion = 1`, `qa_contrast = 1` or `flow_artifact = 1` on any of its slices | `stage_splits`, step 2 | 152 studies removed (`data/cohort/excluded_quality_flag_152.csv`), **2,486 studies analysed** |
| Volume check | Keep studies whose lung-masked volume exists | `stage_splits`, step 3 | all 2,486 passed |
| Patient-level split | Stratified on the patient label, 70/15/15, `random_state = 42` | `stage_splits`, step 4 | 1,740 train / 373 validation / 373 test |

**Series selection.** In the RSNA training set every study contains exactly one series (7,279 studies, 7,279 series; `train.csv`). No series-selection rule is therefore needed, and none exists in the code. Where the code needs a series it takes the first `SeriesInstanceUID` of the study (`groupby('StudyInstanceUID').agg('first')`), which is the only one.

The subset is not a random sample. The exam-level prevalence of PE is 36.3 % in the 2,638 selected studies (35.5 % among the 2,486 analysed studies, 883 PE-positive) against 30.4 % in the remaining 4,641 studies. The reason is unknown; the manuscript says so.

## 2. Slice order and the central 90 % of each volume

All steps below are in `stage_splits` (step 5) unless stated otherwise.

1. All `*.dcm` files of the series are read (header only, `stop_before_pixels=True`).
2. For each file the z-coordinate `ImagePositionPatient[2]` is taken (a file without this tag gets 0.0; a file that cannot be read is skipped).
3. The slices are **sorted by ascending z**. The rank after sorting is the slice index `i = 0 … n-1` (column `nifti_slice_idx` in `slice_table.csv.gz`). The NIfTI and `.npy` slice files use the same index, so the z-axis of the NIfTI volumes must follow the same order (see the note on DICOM-to-NIfTI conversion in the README).
4. The normalised position is `z_norm = i / (n-1)`.
5. **Only slices with 0.05 ≤ `z_norm` ≤ 0.95 are kept**, i.e. the central 90 % of the volume; the outer 5 % at each end are dropped. Slices without a label in `train.csv` are also dropped.
6. The slices that are kept form the slice table: 546,967 slices of 2,486 studies (`data/cohort/slice_table.csv.gz`). Only these slices are used as samples for training, validation and testing.

**Order of patient-label creation and trimming.** The patient label is created **first, from all slices of the study** (PE-positive if any slice has `pe_present_on_image = 1`; `stage_splits`, step 1). The z-trimming comes afterwards and does not change the label. This order does not matter in this cohort: the retained slice table gives the same patient label for all 2,486 studies, because no study has its positive slices only in the outer 5 %. The label of each patient is in `data/cohort/patient_split.csv` (`pe_label`).

**Neighbouring slices.** The input is 2.5-D: slice `z` is stacked with `z-1` and `z+1` as three channels (`PEDataset`). At the two ends of the retained range one neighbour lies in the trimmed 5 % band. The two preprocessing variants treat this slightly differently:

* *Masked variants*: `stage_npy_masked` caches `z-1`, `z` and `z+1` of every retained slice from the NIfTI volume (clamped at the first and last slice of the volume), so the real neighbour is used. The trimmed slices are cached only as neighbours and never serve as samples.
* *Raw-DICOM variant*: `stage_npy_dicom` caches only the retained slices. At the first and last retained slice the missing outer neighbour is therefore replaced by the centre slice itself (`read_npy_safe`). This affects two slices per study, about 1 % of all samples.

**Patient score.** The score of a patient is the mean of the three highest slice probabilities (top-3 mean). Maximum and top-5 mean are reported as secondary rules.

**Second trim (`masked_crop320` only).** For the cropped variant a further 10 % of the retained slices is removed at each end of every study (`stage_crop320`, `TRIM = 0.10`). The cropped variant is a secondary comparison and not the benchmark configuration.

## 3. Resampling

**No resampling is done in the experiments reported in the paper.**

* In-plane: all volumes are used at their native 512 × 512 matrix. A model that expects another size gets a bilinear resize of the already windowed image on the fly (`PEDataset`, `cv2.INTER_LINEAR`): Swin-Tiny and FocalNet-Small at 224 × 224 in the benchmark, 512 × 512 in the additional experiments. The 320-px variant is a bounding-box crop that is resized to 320 × 320.
* Through-plane: the slice spacing of each study is kept as it is. Neighbouring slices are therefore adjacent slices of the acquisition, whatever their spacing. In the 2,638 studies the DICOM slice thickness is 1.25 mm in 92 % of the studies (2,435 studies; range 0.625–5 mm, mean 1.28 mm); `data/cohort/slice_spacing.csv` gives the number of slices and the slice thickness per study. If the slices are contiguous, a 2.5-D triplet covers about 2.5 mm in a typical study and up to 10 mm in the study with 5 mm slices. The inter-slice distance computed from `ImagePositionPatient` is not published here.
* HU values: raw DICOM pixel values times `RescaleSlope` plus `RescaleIntercept`. Slices are cached as raw-HU `float32` arrays; the window [−100, 700] HU is applied at load time and scaled to [0, 1] (`window_hu`), which is also what makes the HU-window ablation possible without re-creating the data.

A 3-D resampled variant exists in the author's working folder (`zpos_mapping_3d*.csv`), but it is not part of the manuscript and not part of this repository.

## 4. Lung masking

`stage_lung_mask` (`scripts/01_lung_masking.py`). The volumes of the paper were created with the original Colab notebook (`legacy/original_masking_colab.ipynb`), which performs the same steps in three passes; the pipeline stage is the consolidated version of that code:

1. Lung segmentation with the pre-trained `lungmask` U-net (model R231, default `LMInferer`); left and right lung labels are merged into one binary mask.
2. For every axial slice the 2-D convex hull of this mask is computed. The hull also encloses the mediastinum and the central pulmonary arteries; slices without lung voxels stay empty.
3. Voxels inside the hull keep their HU value; all others are set to −1024 HU. The output is `volume_convex_masked.nii.gz` with the header of the input volume.

The masks were not checked slice by slice; a study with an empty mask is rejected and listed in `OUTPUT/lung_mask/lung_mask_errors.csv`. The `lungmask` version was not pinned in the original work.

## 5. Known data quirks

* **Repeated SOP identifiers.** In 13 studies (all in the training or validation set, none in the test set) the same `SOPInstanceUID` appears at 2–3 consecutive slice indices of the slice table (445 repeated rows in total, i.e. 0.08 % of the 546,967 slices). The raw-DICOM cache is addressed by SOP identifier, so for these studies the raw-DICOM variant reads the same file for the repeated indices, whereas the masked variant reads distinct slices of the NIfTI volume. The effect on the reported results is expected to be negligible, but it has not been quantified.
* **Edge neighbours in the raw-DICOM variant** are replaced by the centre slice (see Section 2), which does not happen in the masked variants.
