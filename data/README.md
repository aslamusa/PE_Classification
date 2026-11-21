# Cohort and identifier files

All identifiers are the anonymised identifiers of the public RSNA-STR Pulmonary Embolism Detection 2020 training set (`StudyInstanceUID`, `SeriesInstanceUID`, `SOPInstanceUID`) and the patient names of the public FUMPE and CAD-PE data sets. No image data and no other patient information are distributed.

## `cohort/`

| File | Rows | Content |
|---|---|---|
| `selected_study_ids_2638.txt` | 2,638 | The studies taken from the 7,279 studies of the RSNA training set (first 2,638 study folders, in folder order). One identifier per line, in the order of first appearance in the author's table. |
| `analysed_study_ids_2486.txt` | 2,486 | The studies analysed in the paper: the 2,638 minus the 152 studies with a quality flag. |
| `excluded_quality_flag_152.csv` | 152 | The removed studies with their flags (`qa_motion`, `qa_contrast`, `flow_artifact`; 102 flow artefact only, 29 contrast only, 15 motion only, 6 with two flags) and `reason`. |
| `patient_split.csv` | 2,486 | One row per analysed study: `StudyInstanceUID`, `SeriesInstanceUID`, `split` (train / val / test), `pe_label` (1 = PE on any slice), quality flags. This is the split used by every experiment (stratified, 70/15/15, seed 42). |
| `split_train_1740.txt`, `split_val_373.txt`, `split_test_373.txt` | 1,740 / 373 / 373 | The same split as plain identifier lists. PE-positive: 618 / 133 / 132 (35.5 % / 35.7 % / 35.4 %). |
| `slice_table.csv.gz` | 546,967 | Every slice used as a sample: `StudyInstanceUID`, `series_masked` (series identifier), `SOPInstanceUID`, `nifti_slice_idx` (rank along z after sorting by `ImagePositionPatient[2]`), `z_norm`, `split`, `pe_present_on_image` (slice label). Only the central 90 % of every volume is listed. Output of `scripts/02_make_patient_split.py`. |
| `slice_spacing.csv` | 2,638 | `n_slices` and DICOM `slice_thickness_mm` per selected study. |
| `external_fumpe_patient_ids.txt`, `external_cadpe_patient_ids.txt` | 35 / 91 | Patients of the external cohorts (`PAT001` … `PAT035` for FUMPE; three-digit numbers and `eXXXX` names for CAD-PE) as named in the label tables. |

Read the gzip file directly with `pandas.read_csv("data/cohort/slice_table.csv.gz")`.

## `external/`

`fumpe_slice_emboli.csv`, `cadpe_slice_emboli.csv`: slice-level labels of the external cohorts (`patient_id, slice_index, has_emboli, emboli_voxel`; `has_emboli` = 1 when the slice contains an annotated embolus). The CT volumes of these cohorts are not distributed; they come from the original FUMPE and CAD-PE sources.

## Re-creating the lists

`python scripts/02_make_patient_split.py --base-dir <BASE>` re-creates `hasta_split.csv` (= `patient_split.csv`) and `zpos_mapping.csv` (= `slice_table.csv.gz`) from `train.csv` and the DICOM headers. The split is deterministic for the same input table. This was checked: the quality filter and the stratified split of `stage_splits` (steps 1–4), run on the RSNA `train.csv` restricted to `selected_study_ids_2638.txt`, give the same 2,486 studies and the same train/val/test assignment as `patient_split.csv` (0 differences). The z-ordering step (5) needs the DICOM headers and could not be re-run for this check.
