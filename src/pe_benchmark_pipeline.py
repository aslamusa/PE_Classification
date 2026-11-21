#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
 HIGH-RESOLUTION PULMONARY EMBOLISM DETECTION ON CT:
 A BENCHMARK OF CNN AND TRANSFORMER ARCHITECTURES WITH LUNG MASKING
 -- Reference implementation of every experiment reported in the manuscript --
===============================================================================

This single file contains the code of all experiments that appear in the paper
and nothing else. It is organised as independent, restartable STAGES that are
selected from the command line:

    python pe_benchmark_pipeline.py --base-dir <DIR> <stage> [stage options]

-------------------------------------------------------------------------------
 STAGE OVERVIEW (in the order in which they are normally run)
-------------------------------------------------------------------------------
  A. DATA PREPARATION
     lung-mask      Original NIfTI CT -> lungmask (R231) segmentation -> slice-wise
                    convex hull -> volume_convex_masked.nii.gz (outside = -1024 HU).
                    Runs once; every `masked_*` experiment starts from its output.
     splits         Patient-level train/val/test split (70/15/15), slice-level
                    z-position mapping, and the deliberately LEAKED slice-level
                    split used in the data-leakage experiment.
     npy-masked     Lung-masked NIfTI volumes  -> one raw-HU .npy per slice.
     npy-dicom      Original DICOM slices      -> one raw-HU .npy per slice.
     crop320        Lung-masked slices -> 10 % z-trim + lung bounding-box crop
                    -> 320x320 ("masked_crop320" dataset).

  B. MAIN BENCHMARK (7 architectures x 3 preprocessing strategies)
     train          Train + validate + test ONE (model, dataset) pair.
     train-all      Loop over all 21 pairs.
     summarize      Collect results into tables / model x dataset heat-map.

  C. STATISTICAL AND CALIBRATION ANALYSIS (7 models, masked_clean)
     cache-logits   One inference pass per model on val+test; logits are cached
                    and re-used by the next three stages.
     delong         All 21 pairwise DeLong tests + bootstrap 95 % CIs.
     calibration    Raw vs temperature scaling vs isotonic regression
                    (patient-level, max aggregation) incl. Brier score / ECE.
     calib-diagnosis  Slice-level vs patient-level calibration of ConvNeXt-Small;
                    shows that max-aggregation compresses the probability range.
     efficiency     Parameters, GFLOPs, latency and throughput of the 7 models.

  D. ABLATIONS (ConvNeXt-Small, masked_clean)
     ablation-resolution   Input size 224 / 320 / 384 (512 = benchmark run).
     ablation-hu           Four alternative HU windows ([-100,700] = benchmark).

  E. INTERPRETABILITY AND EXTERNAL VALIDATION
     gradcam        Grad-CAM for 10 TP / 10 FP / 10 FN / 10 TN test patients.
     external       Inference-only validation on FUMPE and CAD-PE (slice level
                    = primary, patient level = secondary) + ROC figure.

  F. METHODOLOGICAL EVIDENCE
     leakage        EfficientNet-B0 trained with a patient-level split vs a
                    slice-level (leaky) split; reports patient overlap and AUC.

-------------------------------------------------------------------------------
 INPUT DATA (not distributed with this file)
-------------------------------------------------------------------------------
  * RSNA-STR Pulmonary Embolism Detection 2020 training data (DICOM + train.csv).
    `--train-csv` must point to train.csv restricted to the studies that are
    available locally (the paper uses 2,486 studies after quality filtering).
  * Original CT volumes as NIfTI, one per series, array order (H, W, Z), raw HU:
    `<nifti-orig-root>/<study>/<series>/volume.nii.gz` (DICOM -> NIfTI conversion
    was done beforehand and is not part of this file). Used by `lung-mask`.
  * Lung-masked CT volumes, one NIfTI per series (file name
    `volume_convex_masked.nii.gz`, voxels outside the lung/mediastinal convex
    hull set to -1024 HU) in `<nifti-masked-root>/<study>/<series>/`. They are
    created by the `lung-mask` stage; all later stages read them.
  * FUMPE and CAD-PE CT volumes, converted beforehand to one float32 array per
    patient of shape (n_slices, 512, 512) in raw HU (already lung-masked), plus
    one label table per cohort with columns
        patient_id, slice_index, has_emboli, emboli_voxel.

-------------------------------------------------------------------------------
 DIRECTORY LAYOUT CREATED UNDER --base-dir
-------------------------------------------------------------------------------
  OUTPUT/lung_mask/              lung_mask_errors.csv (+ optional intermediate masks)
  OUTPUT/splits/                 hasta_split.csv, zpos_mapping*.csv
  OUTPUT/npy_dicom_slices/       {study}_{z}.npy      (raw HU)
  OUTPUT/npy_masked_slices/      {study}_{z}.npy      (raw HU, lung masked)
  OUTPUT/npy_masked_slices_320/  {study}_{z}.npy      (raw HU, cropped, 320x320)
  OUTPUT/checkpoints/            best_{experiment}.pth, history_{experiment}.csv
  OUTPUT/results/                one folder per experiment/analysis + registry
                                 all_experiments.json
  OUTPUT/cache/                  cached logits
  OUTPUT/logs/                   training logs

-------------------------------------------------------------------------------
 REQUIREMENTS
-------------------------------------------------------------------------------
  python>=3.9, torch, timm, albumentations, opencv-python, numpy, pandas,
  scipy, scikit-learn, scikit-image, matplotlib, tqdm, nibabel, pydicom,
  lungmask (lung-mask stage only), thop (efficiency only).
  A CUDA GPU is required for training. Exact package versions are written to
  the log of every run (see `log_environment`).

-------------------------------------------------------------------------------
 REPRODUCIBILITY NOTES AND KNOWN LIMITATIONS (stated for transparency)
-------------------------------------------------------------------------------
  1. Seed 42 is set everywhere, but cuDNN benchmark mode and bfloat16 autocast
     are enabled for speed, so re-training is NOT bit-wise deterministic;
     small run-to-run AUC differences (~0.01) are expected.
  2. Patient-level scores: the `train` stage reports max, top-3 mean and
     top-5 mean aggregation of slice probabilities (model selection uses top-3).
     The `delong` stage uses MAX aggregation by default (`--aggregation`
     changes this); `calibration` and `calib-diagnosis` always use the maximum
     slice logit.
  3. Operating points (sensitivity / specificity) use the threshold that
     maximises Youden's J. In `train` (and therefore the ablations) and `gradcam` this
     threshold is derived on the TEST set, and in `external` on the external cohort itself;
     such values are optimistic and are descriptive only. AUCs do not depend on
     any threshold.
  4. Grad-CAM shows, for each selected patient, the slice with the highest
     predicted probability; the slice is not verified against the embolus
     annotation.
  5. The `lung-mask` stage uses the pre-trained `lungmask` package with its default
     model (R231); the package version is not pinned in the original work, so
     record `pip show lungmask` when re-running it. Masks were not manually
     checked slice by slice; empty masks are rejected and logged.
  6. Swin-Tiny and FocalNet-Small are run at 224x224 (their pre-training
     resolution); all other models use 512x512 (320x320 for masked_crop320).
===============================================================================
"""

import os
import sys
import json
import time
import random
import logging
import argparse
import warnings
import traceback
import platform
from datetime import datetime
from itertools import combinations
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast, GradScaler
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import timm
import albumentations as A
from tqdm import tqdm
from scipy import stats
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_auc_score, roc_curve, confusion_matrix,
                             brier_score_loss)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

# ============================================================================
# BLOCK 1 - GLOBAL SETTINGS
# Fixed hyper-parameters of the study, the model registry and the three
# preprocessing strategies ("datasets"). Nothing here is stage specific.
# ============================================================================
SEED = 42
Z_MIN, Z_MAX = 0.05, 0.95          # keep slices between 5 % and 95 % of z-range
DEFAULT_HU = (-100, 700)           # HU window used by every main experiment

# 7 architectures (timm names). Swin/FocalNet are run at 224x224.
MODEL_REGISTRY = {
    "efficientnet_b0":  "efficientnet_b0",
    "resnet50":         "resnet50",
    "densenet121":      "densenet121",
    "efficientnetv2_s": "tf_efficientnetv2_s.in21k_ft_in1k",
    "swin_tiny":        "swin_tiny_patch4_window7_224",
    "focalnet_small":   "focalnet_small_srf.ms_in1k",
    "convnext_small":   "convnext_small",
}
LOW_RES_MODELS = ("swin_tiny", "focalnet_small")                 # 224x224
NO_DROP_PATH = ("densenet", "resnet", "tf_efficient")            # no stochastic depth
LOW_LR_MODELS = ("swin", "focalnet", "convnext")                 # LR 2e-5

# Training configuration shared by the benchmark and both ablations.
TRAIN_CFG = {
    "batch_size": 32,
    "learning_rate": 2e-4,          # CNNs
    "learning_rate_low": 2e-5,      # Swin / FocalNet / ConvNeXt
    "weight_decay": 1e-2,
    "drop_rate": 0.3,
    "drop_path_rate": 0.15,
    "num_epochs": 30,
    "early_stop_patience": 8,       # on validation patient-level AUC
    "steps_per_epoch": 2000,        # class-balanced sampling, 2000 x 32 samples
    "top_k": 3,
    "use_amp": True,                # bfloat16 autocast
    "num_workers": 0,
    "random_seed": SEED,
    "focal_alpha": 0.65,
    "focal_gamma": 2.0,
}

# Dataset definitions are built after the paths are known (see `get_datasets`).
DATASET_NAMES = ("dicom_clean", "masked_clean", "masked_crop320")

DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
if torch.cuda.is_available():
    torch.cuda.set_device(0)
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False

plt.rcParams.update({"font.family": "serif", "font.size": 11,
                     "axes.titlesize": 12, "axes.labelsize": 11,
                     "legend.fontsize": 9, "figure.dpi": 150})


# ============================================================================
# BLOCK 2 - PATHS
# All locations are derived from --base-dir; every input location can be
# overridden from the command line.
# ============================================================================
class Paths:
    def __init__(self, base, dicom_root=None, nifti_masked_root=None,
                 nifti_orig_root=None, train_csv=None, external_root=None):
        j = os.path.join
        self.base = base
        self.out = j(base, "OUTPUT")
        # --- inputs
        self.dicom_root = dicom_root or j(base, "RSNA_DICOM")
        self.nifti_masked_root = nifti_masked_root or j(base, "RSNA_lung_masked_nifti")
        self.nifti_orig_root = nifti_orig_root            # optional (cohort filter)
        self.train_csv = train_csv or j(base, "train.csv")
        self.external_root = external_root or j(base, "EXTERNAL")
        # --- derived data
        self.npy_dicom = j(self.out, "npy_dicom_slices")
        self.npy_masked = j(self.out, "npy_masked_slices")
        self.npy_crop320 = j(self.out, "npy_masked_slices_320")
        self.split_dir = j(self.out, "splits")
        # --- outputs
        self.ckpt_dir = j(self.out, "checkpoints")
        self.result_root = j(self.out, "results")
        self.log_dir = j(self.out, "logs")
        self.cache_dir = j(self.out, "cache")
        self.all_exp = j(self.result_root, "all_experiments.json")

    def make_dirs(self):
        for d in (self.split_dir, self.ckpt_dir, self.result_root,
                  self.log_dir, self.cache_dir):
            os.makedirs(d, exist_ok=True)


P = None   # set in main()


def get_datasets():
    """The three preprocessing strategies compared in the paper."""
    return {
        "dicom_clean": {            # raw DICOM, no masking, 512x512
            "csv": os.path.join(P.split_dir, "zpos_mapping.csv"),
            "npy_dir": P.npy_dicom, "native_size": 512, "img_size": 512,
            "hu_min": DEFAULT_HU[0], "hu_max": DEFAULT_HU[1],
            "crop_filter": False,
        },
        "masked_clean": {           # lung masked, 512x512
            "csv": os.path.join(P.split_dir, "zpos_mapping.csv"),
            "npy_dir": P.npy_masked, "native_size": 512, "img_size": 512,
            "hu_min": DEFAULT_HU[0], "hu_max": DEFAULT_HU[1],
            "crop_filter": False,
        },
        "masked_crop320": {         # lung masked + bounding-box crop, 320x320
            "csv": os.path.join(P.split_dir, "zpos_mapping_320.csv"),
            "npy_dir": P.npy_crop320, "native_size": 320, "img_size": 320,
            "hu_min": DEFAULT_HU[0], "hu_max": DEFAULT_HU[1],
            "crop_filter": True,
        },
    }


# ============================================================================
# BLOCK 3 - GENERAL UTILITIES
# Logging, seeding, HU windowing, slice reading, the 2.5D dataset, the loss
# function and the model factory. Used by every training / inference stage.
# ============================================================================
def setup_logger(name):
    os.makedirs(P.log_dir, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if logger.handlers:
        logger.handlers.clear()
    fmt = logging.Formatter('%(asctime)s | %(message)s', '%H:%M:%S')
    for h in (logging.FileHandler(os.path.join(P.log_dir, f"{name}.log"),
                                  encoding='utf-8'),
              logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def log_environment(logger):
    """Write software / hardware versions to the log (reproducibility)."""
    logger.info(f"python {platform.python_version()} | torch {torch.__version__} | "
                f"timm {timm.__version__} | albumentations {A.__version__} | "
                f"numpy {np.__version__} | pandas {pd.__version__}")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        logger.info(f"GPU {p.name} | VRAM {p.total_memory / 1024 ** 3:.0f} GB | "
                    f"CUDA {torch.version.cuda}")


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def window_hu(arr, hu_min, hu_max):
    """Clip raw HU to [hu_min, hu_max] and rescale linearly to [0, 1]."""
    return ((np.clip(arr, hu_min, hu_max) - hu_min) /
            (hu_max - hu_min)).astype(np.float32)


def read_npy_safe(npy_dir, study, z, fallback_z, size):
    """Read slice z; fall back to slice fallback_z, then to an empty image."""
    for zz in (z, fallback_z):
        p = os.path.join(npy_dir, f"{study}_{zz}.npy")
        if os.path.exists(p):
            return np.load(p).astype(np.float32)
    return np.zeros((size, size), dtype=np.float32)


def get_img_size(model_key, ds_size):
    """Swin / FocalNet use 224x224, every other model the dataset size."""
    return 224 if model_key in LOW_RES_MODELS else ds_size


def get_lr(model_key):
    name = MODEL_REGISTRY.get(model_key, '')
    return (TRAIN_CFG['learning_rate_low'] if any(t in name for t in LOW_LR_MODELS)
            else TRAIN_CFG['learning_rate'])


TRAIN_AUG = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=10, p=0.5),
    A.RandomBrightnessContrast(0.1, 0.1, p=0.3),
    A.GaussNoise(var_limit=(0, 0.005), p=0.2),
])

LABEL_COL = 'pe_present_on_image'


class PEDataset(Dataset):
    """
    2.5D slice dataset. Each sample stacks the neighbouring slices
    [z-1, z, z+1] of one study as the three input channels. Slices are stored
    as raw HU and windowed on the fly, which is what makes the HU-window
    ablation possible without re-creating the data.
    """

    def __init__(self, df, ds_cfg, img_size, split='train'):
        self.df = df.reset_index(drop=True)
        self.cfg = ds_cfg
        self.img_size = img_size
        self.aug = TRAIN_AUG if split == 'train' else None

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        study, z = row['StudyInstanceUID'], int(row['nifti_slice_idx'])
        nd, sz = self.cfg['npy_dir'], self.cfg['native_size']
        lo, hi = self.cfg['hu_min'], self.cfg['hu_max']
        chans = [window_hu(read_npy_safe(nd, study, z + d, z, sz), lo, hi)
                 for d in (-1, 0, 1)]
        img = np.stack(chans, axis=-1)
        if self.aug:
            img = self.aug(image=img)['image']
        if img.shape[0] != self.img_size:
            img = cv2.resize(img, (self.img_size, self.img_size),
                             interpolation=cv2.INTER_LINEAR)
        img = np.nan_to_num(img.transpose(2, 0, 1), nan=0.0)
        return (torch.tensor(img, dtype=torch.float32),
                torch.tensor(float(row[LABEL_COL]), dtype=torch.float32))


class FocalLoss(nn.Module):
    """alpha-balanced binary focal loss (Lin et al., 2017)."""

    def __init__(self, alpha=0.65, gamma=2.0):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma

    def forward(self, logits, target):
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
        pt = torch.exp(-bce)
        a_t = self.alpha * target + (1 - self.alpha) * (1 - target)
        return (a_t * (1 - pt) ** self.gamma * bce).mean()


def build_model(model_key, pretrained=True, regularise=True):
    """timm model with a single-logit head; ImageNet weights for training."""
    torch.cuda.empty_cache()
    name = MODEL_REGISTRY[model_key]
    kwargs = dict(pretrained=pretrained, in_chans=3, num_classes=1)
    if regularise:
        kwargs['drop_rate'] = TRAIN_CFG['drop_rate']
        if not any(s in name for s in NO_DROP_PATH):
            kwargs['drop_path_rate'] = TRAIN_CFG['drop_path_rate']
    return timm.create_model(name, **kwargs).to(DEVICE)


def load_checkpoint(model_key, exp_name):
    """Instantiate a model (no pre-trained download) and load a trained checkpoint."""
    model = build_model(model_key, pretrained=False, regularise=False)
    ckpt = torch.load(os.path.join(P.ckpt_dir, f"best_{exp_name}.pth"),
                      map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model, ckpt


def load_split_df(ds_cfg, split_col='split'):
    """Read a slice table; optional bounding-box validity filter; split column alias."""
    df = pd.read_csv(ds_cfg["csv"])
    if ds_cfg.get("crop_filter"):
        df = df[df['crop_valid'] == True].reset_index(drop=True)
    if split_col != 'split':
        df['split'] = df[split_col]
    return df


# ============================================================================
# BLOCK 4 - METRIC UTILITIES
# Patient-level aggregation, ROC operating point, bootstrap CI, calibration
# measures. Shared by the benchmark, ablations and all analysis stages.
# ============================================================================
def aggregate_patients(df, probs, label_col=LABEL_COL):
    """One row per study: label and max / top-3 mean / top-5 mean slice probability."""
    d = df.reset_index(drop=True).copy()
    d['prob'] = np.asarray(probs, dtype=np.float64)
    rows = []
    for study, g in d.groupby('StudyInstanceUID'):
        ps = np.sort(g['prob'].values)[::-1]
        rows.append({'study': study, 'label': int(g[label_col].max()),
                     'max': float(ps[0]), 'top3': float(ps[:3].mean()),
                     'top5': float(ps[:5].mean())})
    return pd.DataFrame(rows)


def roc_metrics(labels, scores):
    """AUC plus operating point at the Youden-J threshold (see note 3 in the header)."""
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    if len(set(labels)) < 2:
        return {'auc': 0.5, 'threshold': 0.5, 'sensitivity': 0.0,
                'specificity': 0.0, 'precision': 0.0, 'f1': 0.0,
                'tp': 0, 'tn': 0, 'fp': 0, 'fn': 0,
                'fpr': [0.0, 1.0], 'tpr': [0.0, 1.0]}
    auc = roc_auc_score(labels, scores)
    fpr, tpr, thr = roc_curve(labels, scores)
    thr_opt = float(thr[np.argmax(tpr - fpr)])
    pred = (scores >= thr_opt).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, pred).ravel()
    sens = tp / (tp + fn + 1e-8)
    spec = tn / (tn + fp + 1e-8)
    prec = tp / (tp + fp + 1e-8)
    f1 = 2 * prec * sens / (prec + sens + 1e-8)
    return {'auc': float(auc), 'threshold': thr_opt,
            'sensitivity': float(sens), 'specificity': float(spec),
            'precision': float(prec), 'f1': float(f1),
            'tp': int(tp), 'tn': int(tn), 'fp': int(fp), 'fn': int(fn),
            'fpr': fpr.tolist(), 'tpr': tpr.tolist()}


def bootstrap_auc_ci(scores, labels, n_boot=1000, seed=SEED):
    """Percentile bootstrap 95 % CI of the AUC (resampling cases)."""
    rng = np.random.default_rng(seed)
    scores, labels = np.asarray(scores), np.asarray(labels)
    n, aucs = len(labels), []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(labels[idx])) < 2:
            continue
        aucs.append(roc_auc_score(labels[idx], scores[idx]))
    if not aucs:
        return float('nan'), float('nan')
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def expected_calibration_error(probs, labels, n_bins=10):
    """Equal-width ECE; also returns per-bin confidence/accuracy for reliability plots."""
    probs, labels = np.asarray(probs), np.asarray(labels)
    edges = np.linspace(0, 1, n_bins + 1)
    ece, bins = 0.0, []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (probs >= lo) & (probs < hi) if i < n_bins - 1 else (probs >= lo) & (probs <= hi)
        if m.sum() == 0:
            bins.append({'n': 0, 'conf': None, 'acc': None})
            continue
        conf, acc = probs[m].mean(), labels[m].mean()
        ece += m.sum() / len(probs) * abs(conf - acc)
        bins.append({'n': int(m.sum()), 'conf': float(conf), 'acc': float(acc)})
    return float(ece), bins


def fit_temperature(logits, labels, bounds=(0.05, 50.0)):
    """Single-parameter temperature scaling fitted by minimising the NLL."""
    logits, labels = np.asarray(logits), np.asarray(labels)

    def nll(T):
        p = np.clip(sigmoid(logits / T), 1e-7, 1 - 1e-7)
        return -(labels * np.log(p) + (1 - labels) * np.log(1 - p)).mean()

    return float(minimize_scalar(nll, bounds=bounds, method='bounded',
                                 options={'xatol': 1e-4}).x)


def update_registry(name, summary):
    """Append an experiment summary to all_experiments.json."""
    reg = {}
    if os.path.exists(P.all_exp):
        with open(P.all_exp, encoding='utf-8') as f:
            reg = json.load(f)
    reg[name] = summary
    with open(P.all_exp, 'w', encoding='utf-8') as f:
        json.dump(reg, f, indent=2, ensure_ascii=False)


def load_registry():
    if os.path.exists(P.all_exp):
        with open(P.all_exp, encoding='utf-8') as f:
            return json.load(f)
    return {}


# ============================================================================
# BLOCK 5 - STAGE `lung-mask`: LUNG SEGMENTATION -> CONVEX HULL -> MASKED CT
# ---------------------------------------------------------------------------
# Creates the lung-masked volumes (`volume_convex_masked.nii.gz`) that every
# `masked_clean` / `masked_crop320` experiment starts from. For every
# (study, series) pair listed in --train-csv:
#   1. read the original CT volume  <nifti-orig-root>/<study>/<series>/volume.nii.gz
#      (NIfTI array order (H, W, Z), raw HU; converted from DICOM beforehand);
#   2. segment the lungs with the pre-trained `lungmask` U-net (R231, Hofmanninger
#      et al. 2020; default LMInferer) and binarise the result (left + right
#      lung label > 0);
#   3. replace, slice by slice (axial), the binary mask by its 2-D CONVEX HULL
#      (skimage.morphology.convex_hull_image). The hull is computed on the union
#      of both lungs, so it also encloses the mediastinum (heart, great vessels,
#      central pulmonary arteries) and juxta-pleural vessels that a plain lung
#      mask would cut off. Slices without lung voxels stay empty;
#   4. keep the CT values inside the hull and set every voxel outside it to
#      -1024 HU (air); the volume is saved with the original affine/header as
#      <nifti-masked-root>/<study>/<series>/volume_convex_masked.nii.gz.
# Series with a missing input, an unreadable file or an empty mask are skipped
# and listed in <OUTPUT>/lung_mask/lung_mask_errors.csv; finished series are
# skipped on a re-run (restartable). With --keep-intermediate the lung mask and
# the convex mask are also written to <OUTPUT>/lung_mask/{lung_masks,convex_masks}.
# Requires: pip install lungmask scikit-image nibabel (a GPU is optional).
# ============================================================================
LUNG_FILL_HU = -1024            # value of every voxel outside the convex hull


def convex_hull_per_slice(mask_hwz):
    """Axial slice-wise 2-D convex hull of a binary (H, W, Z) mask -> uint8 (H, W, Z)."""
    from skimage.morphology import convex_hull_image
    mask_zhw = mask_hwz.transpose(2, 0, 1)
    hull = np.zeros_like(mask_zhw, dtype=np.uint8)
    for i in range(mask_zhw.shape[0]):
        binary = mask_zhw[i] > 0
        if np.any(binary):
            hull[i] = convex_hull_image(binary).astype(np.uint8)
    return hull.transpose(1, 2, 0)


def apply_hull_mask(volume_hwz, hull_hwz, fill=LUNG_FILL_HU):
    """Keep the CT inside the convex hull; set every other voxel to `fill` (float32)."""
    return np.where(hull_hwz > 0, volume_hwz, fill).astype(np.float32)


def stage_lung_mask(args):
    import nibabel as nib
    from lungmask import LMInferer
    src_root = P.nifti_orig_root or os.path.join(P.base, "RSNA_nifti")
    work = os.path.join(P.out, "lung_mask")
    os.makedirs(work, exist_ok=True)
    err_csv = os.path.join(work, "lung_mask_errors.csv")
    pairs = (pd.read_csv(P.train_csv)[['StudyInstanceUID', 'SeriesInstanceUID']]
             .drop_duplicates().reset_index(drop=True))
    if args.max_series:
        pairs = pairs.head(args.max_series)
    print(f"{len(pairs)} series | input {src_root} | output {P.nifti_masked_root}")
    inferer = LMInferer(force_cpu=args.cpu)            # default model: R231
    n_ok = n_skip = 0
    errors = []
    for study, series in tqdm(list(zip(pairs['StudyInstanceUID'], pairs['SeriesInstanceUID'])),
                              ncols=80, desc='lung masking'):
        out_dir = os.path.join(P.nifti_masked_root, study, series)
        out_path = os.path.join(out_dir, "volume_convex_masked.nii.gz")
        if os.path.exists(out_path):
            n_skip += 1
            continue
        try:
            in_path = os.path.join(src_root, study, series, "volume.nii.gz")
            if not os.path.exists(in_path):
                raise FileNotFoundError(f"volume not found: {in_path}")
            nii = nib.load(in_path)
            vol_hwz = nii.get_fdata().astype(np.float32)                    # (H, W, Z)
            if vol_hwz.ndim != 3 or 0 in vol_hwz.shape:
                raise ValueError(f"invalid volume shape {vol_hwz.shape}")
            # lungmask expects (Z, H, W) int16
            lung = inferer.apply(vol_hwz.transpose(2, 0, 1).astype(np.int16))
            lung_hwz = (lung > 0).astype(np.uint8).transpose(1, 2, 0)       # back to (H, W, Z)
            if lung_hwz.sum() == 0:
                raise ValueError("empty lung mask - no lung detected")
            hull_hwz = convex_hull_per_slice(lung_hwz)
            masked = apply_hull_mask(vol_hwz, hull_hwz)
            os.makedirs(out_dir, exist_ok=True)
            # the input header is re-used unchanged (as in the original run): if it stores int16,
            # nibabel writes the float volume as scaled int16 (rounding error < 0.05 HU)
            nib.save(nib.Nifti1Image(masked, nii.affine, nii.header), out_path)
            if args.keep_intermediate:
                for name, arr in (("lung_masks", lung_hwz), ("convex_masks", hull_hwz)):
                    d = os.path.join(work, name, study, series)
                    os.makedirs(d, exist_ok=True)
                    nib.save(nib.Nifti1Image(arr, nii.affine, nii.header),
                             os.path.join(d, f"{name[:-1]}.nii.gz"))
            n_ok += 1
        except Exception as e:                                              # keep going
            errors.append({'StudyInstanceUID': study, 'SeriesInstanceUID': series,
                           'error_type': type(e).__name__, 'message': str(e)[:300],
                           'time': datetime.now().strftime('%Y-%m-%d %H:%M:%S')})
    if errors:
        pd.DataFrame(errors).to_csv(err_csv, mode='a', index=False,
                                    header=not os.path.exists(err_csv))
    print(f"masked: {n_ok} | already present: {n_skip} | failed: {len(errors)}"
          + (f" (see {err_csv})" if errors else ""))


# ============================================================================
# BLOCK 6 - STAGE `splits`: PATIENT-LEVEL SPLIT AND SLICE TABLE
# ---------------------------------------------------------------------------
# What it does
#   1. Aggregates the RSNA slice-level table to one row per study (PE label =
#      any PE-positive slice) and removes studies flagged for motion, poor
#      contrast or flow artefact.
#   2. Keeps studies for which the lung-masked NIfTI volume (and, if
#      --nifti-orig-root is given, the original NIfTI) exists.
#   3. Creates a STRATIFIED PATIENT-LEVEL split: 70 % train / 15 % val /
#      15 % test (seed 42). All slices of a study stay in one partition.
#   4. Reads the z-position of every DICOM slice, discards the outer 5 % at each
#      end of the z-range and writes the slice table `zpos_mapping.csv`
#      (nifti_slice_idx = rank of the slice along z, i.e. the index used in the
#      NIfTI/NPY files).
#   5. Writes `zpos_mapping_leaked.csv`: the SAME slices randomly shuffled and
#      cut 70/15/15 at slice level, ignoring the patient. It is used only by
#      the `leakage` stage to demonstrate the effect of patient-level leakage.
# ============================================================================
def stage_splits(args):
    import pydicom
    logging.getLogger('pydicom').setLevel(logging.ERROR)
    P.make_dirs()
    random.seed(SEED)
    np.random.seed(SEED)

    print("1. Reading RSNA table ...")
    df = pd.read_csv(P.train_csv)
    print(f"   rows: {len(df):,} | studies: {df['StudyInstanceUID'].nunique():,}")

    hasta = df.groupby('StudyInstanceUID').agg({
        'SeriesInstanceUID': 'first', LABEL_COL: 'max',
        'qa_motion': 'max', 'qa_contrast': 'max', 'flow_artifact': 'max',
    }).reset_index()

    print("2. Quality filter (motion / contrast / flow artefact) ...")
    n0 = len(hasta)
    clean = hasta[(hasta['qa_motion'] == 0) & (hasta['qa_contrast'] == 0) &
                  (hasta['flow_artifact'] == 0)].copy()
    print(f"   removed {n0 - len(clean)} studies, kept {len(clean):,} "
          f"(PE+ {int((clean[LABEL_COL] == 1).sum())}, "
          f"PE- {int((clean[LABEL_COL] == 0).sum())})")
    clean['label_binary'] = clean[LABEL_COL].astype(int)

    print("3. Checking that the lung-masked volumes exist ...")

    def find_series(study, root, filename):
        sp = os.path.join(root, study)
        if not os.path.isdir(sp):
            return None
        for d in os.listdir(sp):
            if os.path.exists(os.path.join(sp, d, filename)):
                return d
        return None

    series_m = {}
    for study in tqdm(clean['StudyInstanceUID'], ncols=80, desc='masked NIfTI'):
        s = find_series(study, P.nifti_masked_root, "volume_convex_masked.nii.gz")
        if s:
            series_m[study] = s
    clean['series_masked'] = clean['StudyInstanceUID'].map(series_m)
    keep = clean['series_masked'].notna()
    if P.nifti_orig_root:
        series_o = {}
        for study in tqdm(clean['StudyInstanceUID'], ncols=80, desc='original NIfTI'):
            s = find_series(study, P.nifti_orig_root, "volume.nii.gz")
            if s:
                series_o[study] = s
        keep &= clean['StudyInstanceUID'].map(series_o).notna()
    clean = clean[keep].copy()
    print(f"   studies with all required volumes: {len(clean):,}")

    print("4. Stratified patient-level split 70/15/15 ...")
    train_val, test = train_test_split(clean, test_size=0.15,
                                       stratify=clean['label_binary'],
                                       random_state=SEED)
    train, val = train_test_split(train_val, test_size=0.15 / 0.85,
                                  stratify=train_val['label_binary'],
                                  random_state=SEED)
    clean['split'] = 'train'
    clean.loc[val.index, 'split'] = 'val'
    clean.loc[test.index, 'split'] = 'test'
    for sp in ('train', 'val', 'test'):
        s = clean[clean['split'] == sp]
        pos = int((s['label_binary'] == 1).sum())
        print(f"   [{sp:5}] {len(s):,} patients | PE+ {pos} PE- {len(s) - pos} "
              f"({pos / len(s) * 100:.1f} % PE+)")
    clean.to_csv(os.path.join(P.split_dir, 'hasta_split.csv'), index=False)

    print("5. Reading DICOM z-positions (headers only; this takes a while) ...")
    sop_label = df.set_index('SOPInstanceUID')[LABEL_COL].to_dict()
    records, errors = [], []
    for _, row in tqdm(clean.iterrows(), total=len(clean), ncols=80, desc='z-pos'):
        study, series_m_, split = row['StudyInstanceUID'], row['series_masked'], row['split']
        spath = os.path.join(P.dicom_root, study, series_m_)
        if not os.path.isdir(spath):
            sd = os.path.join(P.dicom_root, study)
            subs = [d for d in os.listdir(sd) if os.path.isdir(os.path.join(sd, d))] \
                if os.path.isdir(sd) else []
            spath = os.path.join(sd, subs[0]) if subs else None
        if not spath or not os.path.isdir(spath):
            errors.append(study)
            continue
        slices = []
        for f in os.listdir(spath):
            if not f.lower().endswith('.dcm'):
                continue
            try:
                dcm = pydicom.dcmread(os.path.join(spath, f), stop_before_pixels=True)
                pos = float(dcm.ImagePositionPatient[2]) \
                    if hasattr(dcm, 'ImagePositionPatient') else 0.0
                slices.append((pos, str(dcm.SOPInstanceUID)))
            except Exception:
                pass
        slices.sort(key=lambda x: x[0])
        n_total = len(slices)
        if n_total == 0:
            errors.append(study)
            continue
        for i, (_, sop) in enumerate(slices):
            z_norm = i / max(n_total - 1, 1)
            if z_norm < Z_MIN or z_norm > Z_MAX:
                continue
            if sop not in sop_label:
                continue
            records.append({'StudyInstanceUID': study, 'series_masked': series_m_,
                            'SOPInstanceUID': sop, 'nifti_slice_idx': i,
                            'z_norm': round(z_norm, 4), 'split': split,
                            LABEL_COL: int(sop_label[sop])})
    df_z = pd.DataFrame(records)
    df_z.to_csv(os.path.join(P.split_dir, 'zpos_mapping.csv'), index=False)
    print(f"   studies without readable DICOM: {len(errors)} | slices kept: {len(df_z):,}")
    for sp in ('train', 'val', 'test'):
        sub = df_z[df_z['split'] == sp]
        print(f"   [{sp:5}] {len(sub):,} slices | PE+ {int(sub[LABEL_COL].sum()):,}")

    print("6. Leaky slice-level split (used only by the `leakage` stage) ...")
    df_l = df_z.sample(frac=1, random_state=SEED).reset_index(drop=True)
    n = len(df_l)
    df_l['split_leaked'] = 'train'
    df_l.loc[int(n * 0.70):int(n * 0.85), 'split_leaked'] = 'val'
    df_l.loc[int(n * 0.85):, 'split_leaked'] = 'test'
    test_st = set(df_l[df_l['split_leaked'] == 'test']['StudyInstanceUID'])
    train_st = set(df_l[df_l['split_leaked'] == 'train']['StudyInstanceUID'])
    print(f"   test patients that also appear in train: "
          f"{len(test_st & train_st)}/{len(test_st)}")
    df_l.to_csv(os.path.join(P.split_dir, 'zpos_mapping_leaked.csv'), index=False)


# ============================================================================
# BLOCK 7 - STAGES `npy-masked`, `npy-dicom`, `crop320`: SLICE CACHES
# ---------------------------------------------------------------------------
# Training reads thousands of random slices per epoch, so the volumes are
# unpacked once into one float32 .npy file per slice. Values are RAW HU; the
# HU window is applied at load time (this is what the HU ablation relies on).
#   npy-masked : lung-masked NIfTI  -> {study}_{z}.npy, for z-1, z, z+1 of every
#                row of zpos_mapping.csv (the neighbours feed the 2.5D input).
#   npy-dicom  : DICOM pixel data * RescaleSlope + RescaleIntercept -> HU.
#   crop320    : per study, union bounding box (voxels > 0 HU) of the masked
#                slices + 8 px padding; the outer 10 % of slices at both ends
#                are discarded (`crop_valid` = False); remaining slices are
#                cropped and resized to 320x320 (bilinear).
# ============================================================================
def stage_npy_masked(args):
    import nibabel as nib
    os.makedirs(P.npy_masked, exist_ok=True)
    zdf = pd.read_csv(os.path.join(P.split_dir, 'zpos_mapping.csv'))
    needed = defaultdict(set)
    for study, z in zip(zdf['StudyInstanceUID'], zdf['nifti_slice_idx'].astype(int)):
        needed[study].update((z - 1, z, z + 1))
    print(f"studies: {len(needed)} | slices: {sum(len(v) for v in needed.values()):,}")

    ok = skip = fail = 0
    for study, zs in tqdm(needed.items(), ncols=80, desc='NIfTI->NPY'):
        sp = os.path.join(P.nifti_masked_root, study)
        nii = None
        if os.path.isdir(sp):
            for ser in os.listdir(sp):
                cand = os.path.join(sp, ser, "volume_convex_masked.nii.gz")
                if os.path.exists(cand):
                    nii = cand
                    break
        if nii is None:
            fail += 1
            continue
        if all(os.path.exists(os.path.join(P.npy_masked, f"{study}_{z}.npy")) for z in zs):
            skip += len(zs)
            continue
        try:
            vol = nib.load(nii).get_fdata(dtype=np.float32)
        except Exception as e:
            print(f"\nERROR {study}: {e}")
            fail += 1
            continue
        n = vol.shape[2]
        for z in zs:
            out = os.path.join(P.npy_masked, f"{study}_{z}.npy")
            if os.path.exists(out):
                skip += 1
                continue
            np.save(out, vol[:, :, min(max(z, 0), n - 1)])
            ok += 1
    print(f"written {ok:,} | skipped {skip:,} | failed studies {fail}")


def stage_npy_dicom(args):
    import pydicom
    logging.getLogger('pydicom').setLevel(logging.ERROR)
    os.makedirs(P.npy_dicom, exist_ok=True)
    df = pd.read_csv(os.path.join(P.split_dir, 'zpos_mapping.csv'))
    errors = skipped = 0
    for _, r in tqdm(df.iterrows(), total=len(df), ncols=80, desc='DICOM->NPY'):
        dst = os.path.join(P.npy_dicom, f"{r['StudyInstanceUID']}_{int(r['nifti_slice_idx'])}.npy")
        if os.path.exists(dst):
            skipped += 1
            continue
        try:
            dcm = pydicom.dcmread(os.path.join(P.dicom_root, r['StudyInstanceUID'],
                                               r['series_masked'], f"{r['SOPInstanceUID']}.dcm"))
            arr = dcm.pixel_array.astype(np.float32)
            arr = arr * float(getattr(dcm, 'RescaleSlope', 1)) + \
                float(getattr(dcm, 'RescaleIntercept', 0))
            np.save(dst, arr)
        except Exception:
            errors += 1
    print(f"skipped (existing): {skipped:,} | errors: {errors:,}")


def stage_crop320(args):
    TARGET, TRIM, PAD, WORKERS = 320, 0.10, 8, 4
    os.makedirs(P.npy_crop320, exist_ok=True)
    df = pd.read_csv(os.path.join(P.split_dir, 'zpos_mapping.csv'))
    studies = df.groupby('StudyInstanceUID')['nifti_slice_idx'].apply(sorted).to_dict()

    def load(study, z):
        p = os.path.join(P.npy_masked, f"{study}_{z}.npy")
        return np.load(p) if os.path.exists(p) else None

    def union_bbox(study, z_list):
        rmin, rmax, cmin, cmax, found = 511, 0, 511, 0, False
        for z in z_list:
            arr = load(study, z)
            if arr is None:
                continue
            m = arr > 0
            if not m.any():
                continue
            rows, cols = np.where(m.any(axis=1))[0], np.where(m.any(axis=0))[0]
            rmin, rmax = min(rmin, rows[0]), max(rmax, rows[-1])
            cmin, cmax = min(cmin, cols[0]), max(cmax, cols[-1])
            found = True
        if not found:
            return (0, 511, 0, 511)
        return (max(0, rmin - PAD), min(511, rmax + PAD),
                max(0, cmin - PAD), min(511, cmax + PAD))

    def process(study, z_list):
        bbox = union_bbox(study, z_list)
        n_trim = max(1, int(len(z_list) * TRIM))
        valid = set(z_list[n_trim:len(z_list) - n_trim])
        rmin, rmax, cmin, cmax = bbox
        res = {}
        for z in z_list:
            if z not in valid:
                res[z] = False
                continue
            dst = os.path.join(P.npy_crop320, f"{study}_{z}.npy")
            if not os.path.exists(dst):
                arr = load(study, z)
                if arr is None:
                    res[z] = False
                    continue
                crop = arr[rmin:rmax + 1, cmin:cmax + 1]
                np.save(dst, cv2.resize(crop, (TARGET, TARGET),
                                        interpolation=cv2.INTER_LINEAR).astype(np.float32))
            res[z] = True
        return study, bbox, res

    bbox_by_study, valid_set = {}, set()
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(process, s, zl) for s, zl in studies.items()]
        for f in tqdm(as_completed(futs), total=len(futs), ncols=80, desc='crop320'):
            study, bbox, res = f.result()
            bbox_by_study[study] = bbox
            valid_set.update((study, z) for z, ok in res.items() if ok)

    keys = list(zip(df['StudyInstanceUID'], df['nifti_slice_idx'].astype(int)))
    df['crop_valid'] = [k in valid_set for k in keys]
    for i, name in enumerate(('crop_rmin', 'crop_rmax', 'crop_cmin', 'crop_cmax')):
        df[name] = df['StudyInstanceUID'].map(lambda s: bbox_by_study.get(s, (0, 511, 0, 511))[i])
    df.to_csv(os.path.join(P.split_dir, 'zpos_mapping_320.csv'), index=False)
    print(f"valid slices: {int(df['crop_valid'].sum()):,}/{len(df):,}")


# ============================================================================
# BLOCK 8 - STAGE `train`: ONE TRAINING / VALIDATION / TEST RUN
# ---------------------------------------------------------------------------
# Used by the benchmark (7 models x 3 datasets), by both ablations and by the
# leakage experiment. Protocol
#   * ImageNet-pre-trained timm backbone, single-logit head, 2.5D input.
#   * AdamW, cosine schedule over 30 epochs, alpha-balanced focal loss
#     (alpha 0.65, gamma 2), bfloat16 autocast, batch 32.
#   * Every epoch = 2,000 steps of class-balanced random sampling (positive and
#     negative slices drawn with equal probability); augmentation = horizontal
#     flip, small shift/scale/rotation, brightness/contrast, Gaussian noise.
#   * Model selection and early stopping (patience 8) on the VALIDATION
#     patient-level AUC (top-3 mean aggregation). The test set is touched once,
#     with the selected checkpoint.
#   * Test: slice-level AUC and patient-level AUC / sensitivity / specificity /
#     precision / F1 for max, top-3 and top-5 aggregation.
# ============================================================================
def train_one_epoch(model, loader, optimizer, criterion, scaler):
    model.train()
    total, preds, labels = 0.0, [], []
    for imgs, lbls in tqdm(loader, desc='  train', ncols=80, leave=False):
        imgs, lbls = imgs.to(DEVICE, non_blocking=True), lbls.to(DEVICE, non_blocking=True)
        optimizer.zero_grad()
        with autocast('cuda', dtype=torch.bfloat16, enabled=TRAIN_CFG['use_amp']):
            out = model(imgs)
            loss = criterion(out.squeeze(1), lbls)
            prob = torch.sigmoid(out.squeeze(1))
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.item()
        preds.extend(prob.detach().float().cpu().numpy())
        labels.extend(lbls.cpu().numpy())
    auc = roc_auc_score(labels, preds) if len(set(labels)) > 1 else 0.0
    return total / len(loader), auc


def validate(model, loader, criterion, df_ref):
    model.eval()
    total, probs, labels = 0.0, [], []
    with torch.no_grad():
        for imgs, lbls in tqdm(loader, desc='  val  ', ncols=80, leave=False):
            imgs, lbls = imgs.to(DEVICE, non_blocking=True), lbls.to(DEVICE, non_blocking=True)
            with autocast('cuda', dtype=torch.bfloat16, enabled=TRAIN_CFG['use_amp']):
                out = model(imgs)
                loss = criterion(out.squeeze(1), lbls.float())
                prob = torch.sigmoid(out.squeeze(1))
            total += loss.item()
            probs.extend(prob.float().cpu().numpy())
            labels.extend(lbls.cpu().numpy())
    slice_auc = roc_auc_score(labels, probs) if len(set(labels)) > 1 else 0.0
    dfh = aggregate_patients(df_ref, probs)
    pat_auc = roc_auc_score(dfh['label'], dfh['top3']) if dfh['label'].nunique() > 1 else 0.0
    pred = (np.array(probs) > 0.5).astype(int)
    try:
        tn, fp, fn, tp = confusion_matrix(labels, pred).ravel()
        sens, spec = tp / (tp + fn + 1e-8), tn / (tn + fp + 1e-8)
    except Exception:
        sens = spec = 0.0
    return total / len(loader), slice_auc, pat_auc, sens, spec


def run_test(model, df_test, ds_cfg, img_size, amp=False):
    """Slice-level inference on the test split and patient-level aggregation."""
    loader = DataLoader(PEDataset(df_test, ds_cfg, img_size, 'test'),
                        batch_size=TRAIN_CFG['batch_size'], shuffle=False,
                        num_workers=TRAIN_CFG['num_workers'])
    model.eval()
    probs, labels = [], []
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        for imgs, lbls in tqdm(loader, desc='  test ', ncols=80, leave=False):
            with autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                p = torch.sigmoid(model(imgs.to(DEVICE, non_blocking=True)).squeeze(1))
            probs.extend(p.float().cpu().numpy())
            labels.extend(lbls.numpy())
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.time() - t0
    slice_auc = roc_auc_score(labels, probs)
    dfh = aggregate_patients(df_test, probs)
    results = {k: roc_metrics(dfh['label'].values, dfh[k].values)
               for k in ('max', 'top3', 'top5')}
    return slice_auc, results, dfh, {'fps': len(labels) / elapsed,
                                     'inference_time_s': elapsed,
                                     'n_test_slices': len(labels)}


def save_run_plots(exp_name, result_dir, history, results):
    """Training curves, ROC curves and confusion matrices (SVG)."""
    hist = pd.DataFrame(history)
    best = hist['vl_hasta_auc'].idxmax()
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    ax[0].plot(hist['epoch'], hist['tr_loss'], 'b-', label='Train')
    ax[0].plot(hist['epoch'], hist['vl_loss'], 'r-', label='Validation')
    ax[0].set(xlabel='Epoch', ylabel='Loss', title='Loss')
    ax[1].plot(hist['epoch'], hist['tr_auc'], 'b-', label='Train AUC')
    ax[1].plot(hist['epoch'], hist['vl_slice_auc'], 'r--', label='Val slice AUC')
    ax[1].plot(hist['epoch'], hist['vl_hasta_auc'], 'g-', lw=2, label='Val patient AUC')
    ax[1].set(xlabel='Epoch', ylabel='AUC', title='AUC')
    ax[2].plot(hist['epoch'], hist['sens'], 'b-o', ms=3, label='Sensitivity')
    ax[2].plot(hist['epoch'], hist['spec'], 'r-s', ms=3, label='Specificity')
    ax[2].set(xlabel='Epoch', title='Validation sensitivity / specificity')
    for a in ax:
        a.axvline(hist['epoch'][best], color='gray', ls='--', lw=1)
        a.legend()
        a.grid(alpha=0.3)
    fig.suptitle(f'Training history - {exp_name}', fontweight='bold')
    fig.tight_layout()
    fig.savefig(os.path.join(result_dir, 'training_history.svg'), format='svg', bbox_inches='tight')
    plt.close(fig)

    clr = {'max': '#E74C3C', 'top3': '#2980B9', 'top5': '#27AE60'}
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for k, m in results.items():
        ax.plot(m['fpr'], m['tpr'], color=clr[k], lw=2,
                label=f"{k.replace('top', 'top-')} aggregation, AUC = {m['auc']:.4f}")
    ax.plot([0, 1], [0, 1], 'k--', lw=1)
    ax.set(xlabel='1 - Specificity', ylabel='Sensitivity', title=f'ROC - {exp_name}')
    ax.legend(loc='lower right')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(result_dir, 'roc_curve.svg'), format='svg', bbox_inches='tight')
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for a, k in zip(ax, ('max', 'top3', 'top5')):
        m = results[k]
        cm = np.array([[m['tn'], m['fp']], [m['fn'], m['tp']]])
        a.imshow(cm, cmap='Blues')
        a.set_xticks([0, 1]); a.set_yticks([0, 1])
        a.set_xticklabels(['PE-', 'PE+']); a.set_yticklabels(['PE-', 'PE+'])
        a.set(xlabel='Predicted', ylabel='Actual',
              title=f"{k.replace('top', 'top-')}  AUC={m['auc']:.4f}  F1={m['f1']:.3f}")
        for i in range(2):
            for j in range(2):
                a.text(j, i, f'{cm[i, j]:,}', ha='center', va='center', fontweight='bold',
                       color='white' if cm[i, j] > cm.max() / 2 else 'black')
    fig.suptitle(f'Confusion matrices (Youden threshold) - {exp_name}', fontweight='bold')
    fig.tight_layout()
    fig.savefig(os.path.join(result_dir, 'confusion_matrices.svg'), format='svg', bbox_inches='tight')
    plt.close(fig)


def run_experiment(model_key, exp_name, ds_cfg, split_col='split', test_amp=False,
                   pretrained=True, extra=None):
    """Train / validate / test one experiment and write checkpoint + results."""
    result_dir = os.path.join(P.result_root, exp_name)
    ckpt_path = os.path.join(P.ckpt_dir, f"best_{exp_name}.pth")
    hist_path = os.path.join(P.ckpt_dir, f"history_{exp_name}.csv")
    os.makedirs(result_dir, exist_ok=True)
    logger = setup_logger(exp_name)
    if exp_name in load_registry():
        logger.info(f"SKIP {exp_name}: already completed.")
        return
    log_environment(logger)
    logger.info("=" * 62)
    logger.info(f"EXPERIMENT {exp_name} | model {model_key} ({MODEL_REGISTRY[model_key]}) "
                f"| HU [{ds_cfg['hu_min']},{ds_cfg['hu_max']}]")
    logger.info("=" * 62)

    img_size = get_img_size(model_key, ds_cfg['img_size'])
    set_seed()
    df = load_split_df(ds_cfg, split_col)
    df_train, df_val, df_test = (df[df['split'] == s].copy() for s in ('train', 'val', 'test'))
    logger.info(f"Slices train {len(df_train):,} | val {len(df_val):,} | test {len(df_test):,} "
                f"| PE+ train {df_train[LABEL_COL].mean() * 100:.1f} % "
                f"| input {img_size}x{img_size} | LR {get_lr(model_key)}")

    y = df_train[LABEL_COL].values.astype(int)
    w = (1.0 / (np.bincount(y, minlength=2) + 1e-8))[y].astype(np.float32)
    sampler = WeightedRandomSampler(w, TRAIN_CFG['steps_per_epoch'] * TRAIN_CFG['batch_size'],
                                    replacement=True)
    train_loader = DataLoader(PEDataset(df_train, ds_cfg, img_size, 'train'),
                              batch_size=TRAIN_CFG['batch_size'], sampler=sampler,
                              num_workers=TRAIN_CFG['num_workers'])
    val_loader = DataLoader(PEDataset(df_val, ds_cfg, img_size, 'val'),
                            batch_size=TRAIN_CFG['batch_size'], shuffle=False,
                            num_workers=TRAIN_CFG['num_workers'])

    model = build_model(model_key, pretrained=pretrained)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    logger.info(f"Parameters: {n_params:.1f} M")
    criterion = FocalLoss(TRAIN_CFG['focal_alpha'], TRAIN_CFG['focal_gamma'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=get_lr(model_key),
                                  weight_decay=TRAIN_CFG['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, TRAIN_CFG['num_epochs'])
    scaler = GradScaler('cuda', enabled=TRAIN_CFG['use_amp'])

    best_auc, patience, history, t_start = -1.0, 0, [], time.time()
    for epoch in range(TRAIN_CFG['num_epochs']):
        t0 = time.time()
        tr_loss, tr_auc = train_one_epoch(model, train_loader, optimizer, criterion, scaler)
        vl_loss, vl_sauc, vl_pauc, sens, spec = validate(model, val_loader, criterion, df_val)
        scheduler.step()
        logger.info(f"Ep {epoch + 1:02d}/{TRAIN_CFG['num_epochs']} | train loss {tr_loss:.4f} "
                    f"AUC {tr_auc:.4f} | val loss {vl_loss:.4f} sliceAUC {vl_sauc:.4f} "
                    f"patientAUC {vl_pauc:.4f} | sens {sens:.3f} spec {spec:.3f} "
                    f"| {(time.time() - t0) / 60:.1f} min")
        history.append({'epoch': epoch + 1, 'tr_loss': tr_loss, 'tr_auc': tr_auc,
                        'vl_loss': vl_loss, 'vl_slice_auc': vl_sauc, 'vl_hasta_auc': vl_pauc,
                        'sens': sens, 'spec': spec, 'epoch_min': (time.time() - t0) / 60})
        pd.DataFrame(history).to_csv(hist_path, index=False)
        track = vl_pauc if vl_pauc > 0 else vl_sauc          # fallback if undefined
        if track > best_auc:
            best_auc, patience = track, 0
            logger.info(f"   new best validation AUC {best_auc:.4f}")
            torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(),
                        'best_auc': best_auc, 'config': TRAIN_CFG}, ckpt_path)
        else:
            patience += 1
            if patience >= TRAIN_CFG['early_stop_patience']:
                logger.info("   early stopping")
                break
    total_min = (time.time() - t_start) / 60
    logger.info(f"Training time {total_min:.1f} min; testing with the best checkpoint ...")

    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    slice_auc, results, dfh, speed = run_test(model, df_test, ds_cfg, img_size, amp=test_amp)
    logger.info(f"TEST {exp_name} | slice AUC {slice_auc:.4f}")
    for k, m in results.items():
        logger.info(f"   {k:<5} AUC {m['auc']:.4f} sens {m['sensitivity']:.3f} "
                    f"spec {m['specificity']:.3f} prec {m['precision']:.3f} F1 {m['f1']:.3f}")
    dfh.to_csv(os.path.join(result_dir, 'test_patient_scores.csv'), index=False)
    save_run_plots(exp_name, result_dir, history, results)

    summary = {'experiment': exp_name, 'model': model_key,
               'timm_name': MODEL_REGISTRY[model_key], 'hu_min': ds_cfg['hu_min'],
               'hu_max': ds_cfg['hu_max'], 'img_size': img_size,
               'val_hasta_auc': float(best_auc), 'best_epoch': int(ckpt['epoch']) + 1,
               'slice_auc': float(slice_auc), 'total_train_min': float(total_min),
               'n_params_M': float(n_params), 'n_train': len(df_train), 'n_val': len(df_val),
               'n_test': len(df_test), 'split_column': split_col,
               'timestamp': datetime.now().isoformat(), **speed, 'results': results}
    if extra:
        summary.update(extra)
    with open(os.path.join(result_dir, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    update_registry(exp_name, summary)
    del model, optimizer, scaler
    torch.cuda.empty_cache()


def stage_train(args):
    ds_cfg = dict(get_datasets()[args.dataset])
    run_experiment(args.model, f"{args.dataset}_{args.model}", ds_cfg,
                   pretrained=not args.no_pretrained)


def stage_train_all(args):
    """All 21 benchmark runs (7 models x 3 datasets). Completed runs are skipped."""
    for ds in DATASET_NAMES:
        for mk in MODEL_REGISTRY:
            try:
                run_experiment(mk, f"{ds}_{mk}", dict(get_datasets()[ds]),
                               pretrained=not args.no_pretrained)
            except Exception:
                tb = traceback.format_exc()
                print(f"[ERROR] {ds}_{mk}\n{tb}")
                with open(os.path.join(P.log_dir, f"ERROR_{ds}_{mk}.txt"), 'w') as f:
                    f.write(tb)
                torch.cuda.empty_cache()


# ============================================================================
# BLOCK 9 - STAGE `summarize`: BENCHMARK TABLES AND HEAT-MAP
# ---------------------------------------------------------------------------
# Reads all_experiments.json and writes (i) a long table with every metric for
# every aggregation rule, (ii) a model x dataset AUC matrix for the chosen
# aggregation rule (--aggregation, default top3) and (iii) the heat-map.
# No best-of-three selection across aggregation rules is made.
# ============================================================================
def stage_summarize(args):
    reg = load_registry()
    agg = args.aggregation
    rows = []
    for ds in DATASET_NAMES:
        for mk in MODEL_REGISTRY:
            e = reg.get(f"{ds}_{mk}")
            if not e:
                continue
            for k, m in e['results'].items():
                rows.append({'dataset': ds, 'model': mk, 'aggregation': k,
                             'patient_auc': m['auc'], 'sensitivity': m['sensitivity'],
                             'specificity': m['specificity'], 'precision': m['precision'],
                             'f1': m['f1'], 'slice_auc': e['slice_auc'],
                             'val_patient_auc': e['val_hasta_auc'],
                             'best_epoch': e['best_epoch'],
                             'train_min': e['total_train_min']})
    if not rows:
        print("No completed benchmark runs found.")
        return
    out = os.path.join(P.result_root, 'comparison')
    os.makedirs(out, exist_ok=True)
    long_df = pd.DataFrame(rows)
    long_df.to_csv(os.path.join(out, 'benchmark_long.csv'), index=False)
    mat = (long_df[long_df['aggregation'] == agg]
           .pivot(index='model', columns='dataset', values='patient_auc')
           .reindex(index=list(MODEL_REGISTRY), columns=list(DATASET_NAMES)))
    mat.to_csv(os.path.join(out, f'benchmark_patient_auc_{agg}.csv'))
    print(f"\nTest patient-level AUC ({agg} aggregation)\n{mat.round(4).to_string()}")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    im = ax.imshow(mat.values.astype(float), cmap='RdYlGn', vmin=0.5, vmax=1.0, aspect='auto')
    ax.set_xticks(range(len(mat.columns))); ax.set_xticklabels(mat.columns, rotation=20, ha='right')
    ax.set_yticks(range(len(mat.index))); ax.set_yticklabels(mat.index)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f'{v:.4f}', ha='center', va='center', fontweight='bold',
                        color='white' if v < 0.75 else 'black')
    plt.colorbar(im, ax=ax, label='Test patient-level AUC')
    ax.set_title(f'Model x preprocessing ({agg.replace("top", "top-")} aggregation)', fontweight='bold')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'model_dataset_heatmap.svg'), format='svg', bbox_inches='tight')
    plt.close(fig)


# ============================================================================
# BLOCK 10 - STAGE `cache-logits`: ONE INFERENCE PASS PER MODEL
# ---------------------------------------------------------------------------
# The DeLong, calibration and calibration-diagnosis analyses all need the
# slice logits of the seven masked_clean models on the validation and test
# splits. To avoid re-running inference for every analysis, the raw logits
# (float32, fp32 inference, no augmentation) are cached in OUTPUT/cache and
# validated against the slice table before re-use.
# ============================================================================
def cached_logits(model_key, split):
    """Return (slice table of `split`, float32 logits) for a masked_clean model."""
    exp_name = f"masked_clean_{model_key}"
    ds_cfg = get_datasets()['masked_clean']
    df = load_split_df(ds_cfg)
    df = df[df['split'] == split].reset_index(drop=True)
    path = os.path.join(P.cache_dir, f"logits_{exp_name}_{split}.npz")
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        if len(z['logits']) == len(df) and \
                (z['nifti_slice_idx'] == df['nifti_slice_idx'].values).all():
            return df, z['logits']
        print(f"[cache] {path} does not match the slice table - recomputing")
    os.makedirs(P.cache_dir, exist_ok=True)
    model, _ = load_checkpoint(model_key, exp_name)
    loader = DataLoader(PEDataset(df, ds_cfg, get_img_size(model_key, 512), 'test'),
                        batch_size=32, shuffle=False, num_workers=0)
    logits = []
    with torch.no_grad():
        for imgs, _ in tqdm(loader, desc=f'  {model_key}/{split}', ncols=80, leave=False):
            logits.extend(model(imgs.to(DEVICE)).squeeze(1).float().cpu().numpy())
    logits = np.asarray(logits, dtype=np.float32)
    np.savez_compressed(path, logits=logits, nifti_slice_idx=df['nifti_slice_idx'].values,
                        label=df[LABEL_COL].values,
                        study=df['StudyInstanceUID'].values.astype(str))
    del model
    torch.cuda.empty_cache()
    return df, logits


def stage_cache_logits(args):
    for mk in (args.models or MODEL_REGISTRY):
        for split in ('val', 'test'):
            cached_logits(mk, split)
            print(f"cached: {mk} / {split}")


def patient_max_logit(df, logits):
    """One row per study: maximum slice logit, label, number of slices."""
    d = pd.DataFrame({'study': df['StudyInstanceUID'].values, 'logit': logits.astype(np.float64),
                      'label': df[LABEL_COL].values})
    g = d.groupby('study')
    return pd.DataFrame({'logit': g['logit'].max(), 'label': g['label'].max().astype(int),
                         'n_slices': g.size()}).reset_index()


# ============================================================================
# BLOCK 11 - STAGE `delong`: STATISTICAL COMPARISON OF THE SEVEN MODELS
# ---------------------------------------------------------------------------
# Patient-level test AUC (aggregation = --aggregation, default max) with a
# percentile bootstrap 95 % CI (1,000 resamples), and the paired DeLong test
# (DeLong et al., 1988) for all 21 model pairs. All models are scored on the
# same test patients, so the correlated-ROC variant of the test is appropriate.
# P-values are two-sided and NOT adjusted for the 21 comparisons.
# ============================================================================
def _structural_components(pos_scores, neg_scores):
    v10 = np.array([np.mean(x > neg_scores) + 0.5 * np.mean(x == neg_scores) for x in pos_scores])
    v01 = np.array([np.mean(y < pos_scores) + 0.5 * np.mean(y == pos_scores) for y in neg_scores])
    return v10.mean(), v10, v01


def delong_test(scores1, scores2, labels):
    """Two-sided DeLong test for two correlated AUCs. Returns auc1, auc2, diff, z, p."""
    labels = np.asarray(labels)
    s1, s2 = np.asarray(scores1), np.asarray(scores2)
    pos, neg = labels == 1, labels == 0
    auc1, a10, a01 = _structural_components(s1[pos], s1[neg])
    auc2, b10, b01 = _structural_components(s2[pos], s2[neg])
    n1, n2 = len(a10), len(a01)
    S10, S01 = np.cov(a10, b10, ddof=1), np.cov(a01, b01, ddof=1)
    cov = S10 / n1 + S01 / n2
    diff = auc1 - auc2
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        return auc1, auc2, diff, np.nan, np.nan
    z = diff / np.sqrt(var)
    return auc1, auc2, diff, z, 2 * (1 - stats.norm.cdf(abs(z)))


def stage_delong(args):
    out = os.path.join(P.result_root, 'delong_all7')
    os.makedirs(out, exist_ok=True)
    scores, labels = {}, None
    for mk in MODEL_REGISTRY:
        df, logits = cached_logits(mk, 'test')
        probs = torch.sigmoid(torch.from_numpy(logits)).numpy()      # float32 probabilities
        t = aggregate_patients(df, probs)
        if labels is None:
            studies, labels = t['study'].values, t['label'].values
        assert (t['study'].values == studies).all(), "patient order differs between models"
        scores[mk] = t[args.aggregation].values
    print(f"Test patients: {len(labels)} (PE+ {int(labels.sum())}), "
          f"aggregation = {args.aggregation}")

    auc_ci = {}
    for mk, s in scores.items():
        lo, hi = bootstrap_auc_ci(s, labels)
        auc_ci[mk] = {'auc': float(roc_auc_score(labels, s)), 'ci_lo': lo, 'ci_hi': hi}
        print(f"  {mk:<18} AUC {auc_ci[mk]['auc']:.4f}  95% CI [{lo:.4f}, {hi:.4f}]")

    rows = []
    for m1, m2 in combinations(scores, 2):
        a1, a2, diff, z, p = delong_test(scores[m1], scores[m2], labels)
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
        rows.append({'model1': m1, 'model2': m2, 'auc1': a1, 'auc2': a2,
                     'diff': diff, 'z': z, 'p': p, 'sig': sig})
    dfp = pd.DataFrame(rows).sort_values('p')
    print(f"\n{'Model 1':<18}{'Model 2':<18}{'AUC1':>8}{'AUC2':>8}{'diff':>9}{'p':>10}  sig")
    for _, r in dfp.iterrows():
        print(f"{r['model1']:<18}{r['model2']:<18}{r['auc1']:>8.4f}{r['auc2']:>8.4f}"
              f"{r['diff']:>+9.4f}{r['p']:>10.4f}  {r['sig']}")
    dfp.to_csv(os.path.join(out, 'delong_pairs.csv'), index=False)
    with open(os.path.join(out, 'delong_all7_results.json'), 'w') as f:
        json.dump({'aggregation': args.aggregation, 'auc_ci': auc_ci,
                   'delong_pairs': rows}, f, indent=2, default=str)
    print(f"\nSaved to {out}")


# ============================================================================
# BLOCK 12 - STAGE `calibration`: RAW vs TEMPERATURE vs ISOTONIC
# ---------------------------------------------------------------------------
# Patient score = maximum slice logit -> sigmoid. Three probability estimates
# are compared on the test patients:
#   raw         sigmoid(max logit)
#   temperature one scalar T fitted on the validation patients (NLL)
#   isotonic    monotone non-parametric map fitted on the validation patients
# Metrics: Brier score (vs the naive prevalence-only predictor p(1-p)),
# equal-width ECE (10 bins), spread of the predicted probabilities. Isotonic
# regression is monotone, so the AUC is unchanged.
# ============================================================================
def stage_calibration(args):
    out = os.path.join(P.result_root, 'calibration_isotonic')
    os.makedirs(out, exist_ok=True)
    results = {}
    for mk in MODEL_REGISTRY:
        dv, lv = cached_logits(mk, 'val')
        dt, lt = cached_logits(mk, 'test')
        pv, pt = patient_max_logit(dv, lv), patient_max_logit(dt, lt)
        yv, yt = pv['label'].values, pt['label'].values
        raw_v, raw_t = sigmoid(pv['logit'].values), sigmoid(pt['logit'].values)

        T = fit_temperature(pv['logit'].values, yv)
        temp_t = sigmoid(pt['logit'].values / T)
        iso = IsotonicRegression(out_of_bounds='clip', y_min=0.0, y_max=1.0).fit(raw_v, yv)
        iso_t = iso.predict(raw_t)

        naive = yt.mean() * (1 - yt.mean())
        res = {'auc': float(roc_auc_score(yt, raw_t)), 'auc_isotonic': float(roc_auc_score(yt, iso_t)),
               'naive_brier': float(naive),
               'brier_raw': float(brier_score_loss(yt, raw_t)),
               'brier_temp': float(brier_score_loss(yt, temp_t)),
               'brier_isotonic': float(brier_score_loss(yt, iso_t)),
               'ece_raw': expected_calibration_error(raw_t, yt)[0],
               'ece_temp': expected_calibration_error(temp_t, yt)[0],
               'ece_isotonic': expected_calibration_error(iso_t, yt)[0],
               'T': T, 'prob_std_raw': float(raw_t.std()), 'prob_std_iso': float(iso_t.std())}
        res['beats_naive'] = bool(res['brier_isotonic'] < naive)
        results[mk] = res

        fig, ax = plt.subplots(1, 3, figsize=(16, 5))
        for a, p, name in ((ax[0], raw_t, f"Raw (Brier {res['brier_raw']:.3f})"),
                           (ax[1], temp_t, f"Temperature scaling (Brier {res['brier_temp']:.3f})"),
                           (ax[2], iso_t, f"Isotonic regression (Brier {res['brier_isotonic']:.3f})")):
            _, bd = expected_calibration_error(p, yt)
            conf = [b['conf'] for b in bd if b['conf'] is not None]
            acc = [b['acc'] for b in bd if b['acc'] is not None]
            a.plot([0, 1], [0, 1], 'k--', lw=1)
            a.bar(conf, acc, width=0.06, alpha=0.7, color='#2980B9', edgecolor='black')
            a.set(xlim=(0, 1), ylim=(0, 1), title=name,
                  xlabel='Mean predicted probability', ylabel='Observed fraction of PE+')
            a.grid(alpha=0.3)
        fig.suptitle(f'{mk} - calibration method comparison (test, patient level)', fontweight='bold')
        fig.tight_layout()
        fig.savefig(os.path.join(out, f'compare_{mk}.png'), dpi=300, bbox_inches='tight')
        plt.close(fig)

    print(f"\n{'Model':<18}{'AUC':>7}{'Naive':>8}{'Br raw':>8}{'Br T':>8}{'Br iso':>8}"
          f"{'ECE raw':>9}{'ECE iso':>9}{'SD raw':>8}{'SD iso':>8}")
    for mk, r in sorted(results.items(), key=lambda kv: kv[1]['brier_isotonic']):
        print(f"{mk:<18}{r['auc']:>7.4f}{r['naive_brier']:>8.4f}{r['brier_raw']:>8.4f}"
              f"{r['brier_temp']:>8.4f}{r['brier_isotonic']:>8.4f}{r['ece_raw']:>9.4f}"
              f"{r['ece_isotonic']:>9.4f}{r['prob_std_raw']:>8.3f}{r['prob_std_iso']:>8.3f}")
    with open(os.path.join(out, 'isotonic_results.json'), 'w') as f:
        json.dump(results, f, indent=2)


# ============================================================================
# BLOCK 13 - STAGE `calib-diagnosis`: WHY DOES POOLING BREAK CALIBRATION?
# ---------------------------------------------------------------------------
# Question: the patient-level Brier score of the raw model is close to the
# naive baseline although the AUC is high. Is the problem the model or the
# aggregation? For ConvNeXt-Small we compare
#   * slice-level calibration (before aggregation) and
#   * patient-level calibration of the maximum slice logit,
# each with its own temperature (fitted on validation data), and show the
# distribution of the calibrated probabilities. Maximum pooling over hundreds
# of slices pushes every patient's score into a narrow band of high logits;
# a single temperature cannot re-expand that band (it is a shape, not a scale
# problem), which motivates the isotonic mapping of the `calibration` stage.
# Also reports the Pearson correlation between the number of slices and the
# maximum logit to rule out a simple slice-count effect.
# ============================================================================
def stage_calib_diagnosis(args):
    out = os.path.join(P.result_root, 'calibration_diagnosis')
    os.makedirs(out, exist_ok=True)
    dv, lv = cached_logits('convnext_small', 'val')
    dt, lt = cached_logits('convnext_small', 'test')
    yv, yt = dv[LABEL_COL].values, dt[LABEL_COL].values

    T_slice = fit_temperature(lv, yv)
    p_s_raw, p_s_cal = sigmoid(lt.astype(np.float64)), sigmoid(lt.astype(np.float64) / T_slice)
    pv, pt = patient_max_logit(dv, lv), patient_max_logit(dt, lt)
    T_pat = fit_temperature(pv['logit'].values, pv['label'].values)
    yp = pt['label'].values
    p_p_raw, p_p_cal = sigmoid(pt['logit'].values), sigmoid(pt['logit'].values / T_pat)
    corr = float(np.corrcoef(pt['n_slices'], pt['logit'])[0, 1])

    ece_s_raw = expected_calibration_error(p_s_raw, yt)[0]
    ece_s_cal = expected_calibration_error(p_s_cal, yt)[0]
    ece_p_raw = expected_calibration_error(p_p_raw, yp)[0]
    ece_p_cal, bins_p = expected_calibration_error(p_p_cal, yp)
    res = {
        'slice_level': {'auc': float(roc_auc_score(yt, p_s_raw)), 'T': T_slice,
                        'brier_raw': float(brier_score_loss(yt, p_s_raw)),
                        'brier_cal': float(brier_score_loss(yt, p_s_cal)),
                        'ece_raw': ece_s_raw, 'ece_cal': ece_s_cal,
                        'naive_brier': float(yt.mean() * (1 - yt.mean()))},
        'patient_level': {'auc': float(roc_auc_score(yp, p_p_raw)), 'T': T_pat,
                          'brier_raw': float(brier_score_loss(yp, p_p_raw)),
                          'brier_cal': float(brier_score_loss(yp, p_p_cal)),
                          'ece_raw': ece_p_raw, 'ece_cal': ece_p_cal,
                          'naive_brier': float(yp.mean() * (1 - yp.mean())),
                          'calibrated_prob_min': float(p_p_cal.min()),
                          'calibrated_prob_max': float(p_p_cal.max()),
                          'calibrated_prob_std': float(p_p_cal.std())},
        'n_slices_vs_logit_correlation': corr}
    with open(os.path.join(out, 'diagnosis_results.json'), 'w') as f:
        json.dump(res, f, indent=2)
    s, p = res['slice_level'], res['patient_level']
    print(f"{'Level':<9}{'AUC':>8}{'Naive':>8}{'Br raw':>8}{'Br cal':>8}{'ECE raw':>9}{'ECE cal':>9}{'T':>8}")
    print(f"{'Slice':<9}{s['auc']:>8.4f}{s['naive_brier']:>8.4f}{s['brier_raw']:>8.4f}"
          f"{s['brier_cal']:>8.4f}{s['ece_raw']:>9.4f}{s['ece_cal']:>9.4f}{T_slice:>8.3f}")
    print(f"{'Patient':<9}{p['auc']:>8.4f}{p['naive_brier']:>8.4f}{p['brier_raw']:>8.4f}"
          f"{p['brier_cal']:>8.4f}{p['ece_raw']:>9.4f}{p['ece_cal']:>9.4f}{T_pat:>8.3f}")
    print(f"calibrated patient probabilities: min {p['calibrated_prob_min']:.3f} "
          f"max {p['calibrated_prob_max']:.3f} SD {p['calibrated_prob_std']:.3f}")
    print(f"corr(number of slices, max logit) = {corr:.3f}")

    C_NEG, C_POS = '#2980B9', '#E74C3C'
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))

    def hist2(a, pr, y, title):
        bins = np.linspace(0, 1, 31)
        a.hist(pr[y == 0], bins=bins, alpha=0.6, color=C_NEG, label='PE−')
        a.hist(pr[y == 1], bins=bins, alpha=0.6, color=C_POS, label='PE+')
        a.set(title=title, xlabel='Predicted probability', ylabel='Count', xlim=(0, 1))
        a.legend(frameon=False)

    hist2(ax[0, 0], p_s_raw, yt, f'(a) Slice level, raw\nSD = {p_s_raw.std():.3f}')
    hist2(ax[0, 1], p_p_raw, yp, f'(b) Patient level, raw (max-pooling)\nSD = {p_p_raw.std():.3f}')
    for lab, col, name in ((0, C_NEG, 'PE−'), (1, C_POS, 'PE+')):
        m = pt['label'].values == lab
        ax[0, 2].scatter(pt['n_slices'][m], pt['logit'][m], s=16, alpha=0.6, color=col, label=name)
    ax[0, 2].set(xlabel='Slices per patient', ylabel='Maximum slice logit',
                 title=f'(c) Slice count vs. maximum logit\nPearson r = {corr:.3f}')
    ax[0, 2].legend(frameon=True, framealpha=0.9, loc='best')
    hist2(ax[1, 0], p_s_cal, yt,
          f'(d) Slice level, temperature-scaled (T = {T_slice:.2f})\nSD = {p_s_cal.std():.3f}')
    hist2(ax[1, 1], p_p_cal, yp,
          f'(e) Patient level, temperature-scaled (T = {T_pat:.2f})\nSD = {p_p_cal.std():.3f}')
    conf = [b['conf'] for b in bins_p if b['conf'] is not None]
    acc = [b['acc'] for b in bins_p if b['acc'] is not None]
    ax[1, 2].plot([0, 1], [0, 1], 'k--', lw=1, label='Perfect calibration')
    ax[1, 2].bar(conf, acc, width=0.08, alpha=0.7, color='#27AE60', edgecolor='black', label='Observed')
    ax[1, 2].set(xlim=(0, 1), ylim=(0, 1), xlabel='Mean predicted probability',
                 ylabel='Observed fraction of PE+',
                 title=f'(f) Patient-level reliability diagram\nECE = {ece_p_cal:.4f}')
    ax[1, 2].legend(frameon=False, loc='upper left')
    for a in ax.ravel():
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'diagnosis_en.png'), dpi=300, bbox_inches='tight')
    fig.savefig(os.path.join(out, 'diagnosis_en.svg'), bbox_inches='tight')
    plt.close(fig)


# ============================================================================
# BLOCK 14 - STAGE `efficiency`: COMPUTATIONAL COST
# ---------------------------------------------------------------------------
# For every architecture at its operating input size: parameter count,
# GFLOPs (thop MACs x 2, one image), single-image latency (batch 1, 100 timed
# runs after 20 warm-up runs) and throughput at batch 32. Timings depend on the
# GPU and are therefore only comparable between rows of the same run.
# ============================================================================
def stage_efficiency(args):
    from thop import profile
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    out = os.path.join(P.result_root, 'efficiency')
    os.makedirs(out, exist_ok=True)
    results = {}
    for mk, name in MODEL_REGISTRY.items():
        size = 224 if mk in LOW_RES_MODELS else 512
        model = timm.create_model(name, pretrained=False, in_chans=3, num_classes=1).to(DEVICE).eval()
        n_params = sum(p.numel() for p in model.parameters())
        try:
            macs, _ = profile(model, inputs=(torch.randn(1, 3, size, size).to(DEVICE),), verbose=False)
            gflops = macs * 2 / 1e9
        except Exception as e:
            print(f"  thop failed for {mk}: {e}")
            gflops = None
        x1 = torch.randn(1, 3, size, size).to(DEVICE)
        with torch.no_grad():
            for _ in range(20):
                model(x1)
            sync()
            times = []
            for _ in range(100):
                sync()
                t0 = time.time()
                model(x1)
                sync()
                times.append((time.time() - t0) * 1000)
            x32 = torch.randn(32, 3, size, size).to(DEVICE)
            for _ in range(5):
                model(x32)
            sync()
            t0 = time.time()
            for _ in range(20):
                model(x32)
            sync()
            fps32 = 32 * 20 / (time.time() - t0)
        t = np.array(times)
        results[mk] = {'timm_name': name, 'img_size': size, 'params_M': n_params / 1e6,
                       'gflops': gflops, 'latency_ms_b1': float(t.mean()),
                       'latency_std_ms': float(t.std()), 'latency_p95_ms': float(np.percentile(t, 95)),
                       'fps_b1': float(1000 / t.mean()), 'fps_b32': float(fps32)}
        r = results[mk]
        print(f"{mk:<18}{size:>4}px {r['params_M']:>7.2f} M "
              f"{(r['gflops'] or float('nan')):>8.2f} GFLOPs "
              f"{r['latency_ms_b1']:>7.2f} ms  {r['fps_b32']:>8.1f} FPS(b=32)")
        del model
        torch.cuda.empty_cache()
    with open(os.path.join(out, 'efficiency_metrics.json'), 'w') as f:
        json.dump(results, f, indent=2)


# ============================================================================
# BLOCK 15 - STAGES `ablation-resolution` AND `ablation-hu`
# ---------------------------------------------------------------------------
# Both ablations re-train ConvNeXt-Small on masked_clean with EXACTLY the
# protocol of Block 7 and change one factor only:
#   ablation-resolution  input size 224 / 320 / 384 (slices are resized from
#                        512 after augmentation). 512x512 is the benchmark run
#                        `masked_clean_convnext_small`.
#   ablation-hu          HU window [lo, hi] applied to the raw-HU slices:
#                        narrow_mediast [-150,350], vascular_tight [0,500],
#                        very_wide [-200,1000], contrast_narrow [100,500].
#                        [-100,700] is the benchmark run.
# Test inference of these runs uses bfloat16 autocast (as in the reported runs);
# the throughput stored in the summary is the test-set inference speed.
# ============================================================================
HU_WINDOWS = {"narrow_mediast": (-150, 350), "vascular_tight": (0, 500),
              "very_wide": (-200, 1000), "contrast_narrow": (100, 500)}


def stage_ablation_resolution(args):
    for size in args.sizes:
        cfg = dict(get_datasets()['masked_clean'])
        cfg['img_size'] = size
        run_experiment('convnext_small', f"resolution_ablation_convnext_{size}", cfg,
                       test_amp=True, pretrained=not args.no_pretrained,
                       extra={'ablation': 'resolution', 'input_size': size})


def stage_ablation_hu(args):
    for name in args.windows:
        lo, hi = HU_WINDOWS[name]
        cfg = dict(get_datasets()['masked_clean'])
        cfg['hu_min'], cfg['hu_max'] = lo, hi
        run_experiment('convnext_small', f"hu_ablation_{name}_convnext", cfg,
                       test_amp=True, pretrained=not args.no_pretrained,
                       extra={'ablation': 'hu_window', 'window_name': name,
                              'ww': hi - lo, 'wl': (hi + lo) / 2})


# ============================================================================
# BLOCK 16 - STAGE `gradcam`: INTERPRETABILITY (10 TP / 10 FP / 10 FN / 10 TN)
# ---------------------------------------------------------------------------
# ConvNeXt-Small (masked_clean). Patients are classified at the Youden-J
# threshold of the patient-level top-3 score on the TEST set (visualisation
# only; no reported metric depends on it). Ten patients per outcome category
# are drawn at random (seed 42). For each, the slice with the highest predicted
# probability is explained with Grad-CAM (Selvaraju et al., 2017) taken at the
# last depth-wise convolution of the final stage (`stages.3.blocks.2.conv_dw`);
# the map is for the central slice of the 2.5D input. The selected slices are
# not checked against the embolus annotation. The selection table is saved so
# that every panel can be traced back to a patient and slice.
# ============================================================================
class GradCAM:
    def __init__(self, model, layer='stages.3.blocks.2.conv_dw'):
        self.model, self.activations, self.gradients = model, None, None
        mods = dict(model.named_modules())
        target = mods[layer]
        self.layer = layer
        target.register_forward_hook(lambda m, i, o: setattr(self, 'activations', o.detach()))
        target.register_full_backward_hook(lambda m, gi, go: setattr(self, 'gradients', go[0].detach()))

    def __call__(self, tensor):
        self.model.zero_grad()
        with torch.enable_grad():
            t = tensor.clone().requires_grad_(True)
            out = self.model(t)
            out.squeeze().backward()
        cam = F.relu((self.gradients.mean(dim=[2, 3], keepdim=True) * self.activations)
                     .sum(dim=1).squeeze()).cpu().numpy().astype(np.float32)
        lo, hi = cam.min(), cam.max()
        if hi - lo > 1e-8:
            cam = (cam - lo) / (hi - lo)
        return cam, torch.sigmoid(out).item()


def make_overlay(img_gray, cam, size, alpha=0.55):
    cam_r = cv2.resize(cam, (size, size), interpolation=cv2.INTER_LINEAR)
    cam_r = cv2.GaussianBlur(cam_r, (0, 0), sigmaX=size * 0.02)
    m = max(8, size // 30)
    cam_r[:m, :] = cam_r[-m:, :] = cam_r[:, :m] = cam_r[:, -m:] = 0
    if cam_r.max() > 1e-8:
        cam_r /= cam_r.max()
    heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam_r), cv2.COLORMAP_TURBO),
                        cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    rgb = np.stack([img_gray] * 3, axis=-1)
    tissue = cv2.GaussianBlur((img_gray > 0.02).astype(np.float32), (21, 21), 0)[:, :, None]
    overlay = np.clip((1 - alpha) * rgb + alpha * heat * tissue, 0, 1)
    return np.clip(overlay + rgb * (1 - tissue), 0, 1), heat


def stage_gradcam(args):
    n_per_type = args.n_per_type
    exp = 'masked_clean_convnext_small'
    out = os.path.join(P.result_root, f'{exp}_gradcam{2 * n_per_type}')
    os.makedirs(out, exist_ok=True)
    ds_cfg = get_datasets()['masked_clean']
    df, logits = cached_logits('convnext_small', 'test')
    df = df.assign(prob=torch.sigmoid(torch.from_numpy(logits)).numpy().astype(np.float64))

    rows = []
    for study, g in df.groupby('StudyInstanceUID'):
        ps = np.sort(g['prob'].values)[::-1]
        rows.append({'study': study, 'label': int(g[LABEL_COL].max()), 'top3': float(ps[:3].mean())})
    dfh = pd.DataFrame(rows)
    fpr, tpr, thr = roc_curve(dfh['label'], dfh['top3'])
    threshold = float(thr[np.argmax(tpr - fpr)])
    dfh['pred'] = (dfh['top3'] >= threshold).astype(int)
    dfh['rtype'] = np.where(dfh['label'] == 1, np.where(dfh['pred'] == 1, 'TP', 'FN'),
                            np.where(dfh['pred'] == 1, 'FP', 'TN'))
    print(f"Youden threshold (top-3, test) = {threshold:.4f}\n{dfh['rtype'].value_counts().to_string()}")

    model, _ = load_checkpoint('convnext_small', exp)
    cam_fn = GradCAM(model)
    colors = {'TP': '#27AE60', 'FP': '#E74C3C', 'FN': '#E67E22', 'TN': '#2980B9'}
    names = {'TP': 'True positive (PE+)', 'FP': 'False positive (PE-)',
             'FN': 'False negative (PE+)', 'TN': 'True negative (PE-)'}
    selection = []
    for rtype in ('TP', 'FP', 'FN', 'TN'):
        pool = dfh[dfh['rtype'] == rtype]
        n = min(n_per_type, len(pool))
        if n == 0:
            continue
        sample = pool.sample(n, random_state=SEED)
        fig, ax = plt.subplots(n, 3, figsize=(12, 3.8 * n))
        ax = ax[np.newaxis, :] if n == 1 else ax
        fig.suptitle(f'Grad-CAM: {names[rtype]} - ConvNeXt-Small (masked_clean), n={n}',
                     fontweight='bold', color=colors[rtype])
        for i, (_, r) in enumerate(sample.iterrows()):
            g = df[df['StudyInstanceUID'] == r['study']]
            best = g.loc[g['prob'].idxmax()]
            z = int(best['nifti_slice_idx'])
            chans = [window_hu(read_npy_safe(ds_cfg['npy_dir'], r['study'], z + d, z, 512),
                               ds_cfg['hu_min'], ds_cfg['hu_max']) for d in (-1, 0, 1)]
            tensor = torch.tensor(np.stack(chans, 0), dtype=torch.float32).unsqueeze(0).to(DEVICE)
            cam, _ = cam_fn(tensor)
            overlay, heat = make_overlay(chans[1], cam, 512)
            ax[i, 0].imshow(chans[1], cmap='gray', vmin=0, vmax=1)
            ax[i, 1].imshow(heat)
            ax[i, 2].imshow(overlay)
            for a in ax[i]:
                a.axis('off')
            ax[i, 0].set_ylabel(f"P={best['prob']:.2f}\n{r['study'][:10]}", rotation=0,
                                labelpad=60, fontsize=7.5, va='center')
            if i == 0:
                for a, t in zip(ax[i], ('CT slice', 'Grad-CAM', 'Overlay')):
                    a.set_title(t)
            selection.append({'type': rtype, 'study': r['study'], 'slice_idx': z,
                              'slice_prob': float(best['prob']), 'patient_top3': r['top3']})
        fig.tight_layout()
        fig.savefig(os.path.join(out, f'gradcam_{rtype}.svg'), format='svg', bbox_inches='tight')
        plt.close(fig)
    pd.DataFrame(selection).to_csv(os.path.join(out, 'gradcam_selection.csv'), index=False)


# ============================================================================
# BLOCK 17 - STAGE `external`: EXTERNAL VALIDATION ON FUMPE AND CAD-PE
# ---------------------------------------------------------------------------
# The RSNA-trained ConvNeXt-Small (masked_clean) is applied WITHOUT any
# re-training or re-calibration. Each volume (n, 512, 512; raw HU, already
# lung-masked) is windowed to [-100, 700] and fed as 2.5D triplets
# [z-1, z, z+1] (edge slices repeat themselves).
# Reporting levels
#   slice level (primary): every slice vs `has_emboli`; ~50,000 slices.
#                          The bootstrap CI resamples slices as independent
#                          units, so it ignores within-patient correlation and
#                          is narrower than a patient-clustered interval.
#   patient level (secondary): top-3 mean slice probability vs "any emboli
#                          slice". The cohorts contain very few PE-negative
#                          patients (see n_neg in the output); patient-level
#                          specificity is therefore only weakly informative.
# Sensitivity/specificity use the Youden threshold of the evaluated cohort
# itself (optimistic, descriptive). When the NPY and label table disagree in
# slice count, the shorter of the two is used and a warning is printed.
# ============================================================================
def _ext_metrics(labels, scores, name):
    labels, scores = np.asarray(labels), np.asarray(scores)
    m = roc_metrics(labels, scores)
    lo, hi = bootstrap_auc_ci(scores, labels)
    m.update({'name': name, 'n': int(len(labels)), 'n_pos': int(labels.sum()),
              'n_neg': int((labels == 0).sum()), 'ci_lo': lo, 'ci_hi': hi})
    return m


def stage_external(args):
    out = os.path.join(P.result_root, 'external_validation')
    os.makedirs(out, exist_ok=True)
    cohorts = {'FUMPE': ('fumpe_region', 'fumpe_slice_emboli.csv'),
               'CADPE': ('cadpe_region', 'cadpe_slice_emboli.csv')}
    model, _ = load_checkpoint('convnext_small', 'masked_clean_convnext_small')
    lo_hu, hi_hu = DEFAULT_HU

    def predict_volume(path, batch=32):
        vol = window_hu(np.load(path).astype(np.float32), lo_hu, hi_hu)
        n = vol.shape[0]
        probs = np.zeros(n, dtype=np.float32)
        for s in range(0, n, batch):
            e = min(s + batch, n)
            x = np.stack([np.stack([vol[max(0, z - 1)], vol[z], vol[min(n - 1, z + 1)]])
                          for z in range(s, e)])
            with torch.no_grad():
                probs[s:e] = torch.sigmoid(model(torch.from_numpy(x).to(DEVICE)).squeeze(1)).float().cpu().numpy()
        return probs

    slice_rows, patient_rows = [], []
    for cname, (folder, csv) in cohorts.items():
        lab = pd.read_csv(os.path.join(P.external_root, csv), dtype={'patient_id': str})
        for pid in tqdm(sorted(lab['patient_id'].unique()), desc=cname, ncols=80):
            path = os.path.join(P.external_root, folder, f"{pid}.npy")
            if not os.path.exists(path):
                print(f"\n[skip] missing volume: {path}")
                continue
            probs = predict_volume(path)
            g = lab[lab['patient_id'] == pid].sort_values('slice_index')
            if len(probs) != len(g):
                print(f"\n[warning] {pid}: volume {len(probs)} slices vs table {len(g)} - using the minimum")
            k = min(len(probs), len(g))
            y, p = g['has_emboli'].values[:k].astype(int), probs[:k]
            slice_rows += [{'dataset': cname, 'patient_id': pid, 'slice_index': i,
                            'prob': float(p[i]), 'has_emboli': int(y[i])} for i in range(k)]
            patient_rows.append({'dataset': cname, 'patient_id': pid,
                                 'patient_score': float(np.sort(p)[::-1][:3].mean()),
                                 'patient_label': int(y.max()), 'n_slices': k})
    ds, dp = pd.DataFrame(slice_rows), pd.DataFrame(patient_rows)
    ds.to_csv(os.path.join(out, 'slice_level_predictions.csv'), index=False)
    dp.to_csv(os.path.join(out, 'patient_level_predictions.csv'), index=False)

    res = {}
    for level, d, ycol, scol in (('slice', ds, 'has_emboli', 'prob'),
                                 ('patient', dp, 'patient_label', 'patient_score')):
        for key in ('FUMPE', 'CADPE', 'Combined'):
            sub = d if key == 'Combined' else d[d['dataset'] == key]
            res[f'{key}_{level}'] = _ext_metrics(sub[ycol].values, sub[scol].values, f'{key}_{level}')

    print(f"\n{'Cohort':<10}{'Level':<9}{'N':>8}{'N+':>7}{'N-':>7}{'AUC':>8}  {'95% CI':<16}{'Sens':>7}{'Spec':>7}")
    for k in ('FUMPE_slice', 'CADPE_slice', 'Combined_slice',
              'FUMPE_patient', 'CADPE_patient', 'Combined_patient'):
        m = res[k]
        c, lv = k.split('_')
        print(f"{c:<10}{lv:<9}{m['n']:>8}{m['n_pos']:>7}{m['n_neg']:>7}{m['auc']:>8.4f}  "
              f"[{m['ci_lo']:.3f},{m['ci_hi']:.3f}]  {m['sensitivity']:>7.3f}{m['specificity']:>7.3f}")
    with open(os.path.join(out, 'external_validation_results.json'), 'w') as f:
        json.dump({k: {kk: vv for kk, vv in v.items() if kk not in ('fpr', 'tpr')}
                   for k, v in res.items()}, f, indent=2, default=str)

    disp = {'FUMPE': 'FUMPE', 'CADPE': 'CAD-PE', 'Combined': 'Combined'}
    colr = {'FUMPE': '#C0392B', 'CADPE': '#2471A3', 'Combined': '#1E8449'}
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.6))
    for a, level, title in ((ax[0], 'slice', '(a) Slice level'), (ax[1], 'patient', '(b) Patient level')):
        for key in ('FUMPE', 'CADPE', 'Combined'):
            m = res[f'{key}_{level}']
            lab_txt = (f"{disp[key]}: AUC {m['auc']:.3f} (95% CI {m['ci_lo']:.3f}–{m['ci_hi']:.3f})"
                       + (f", {m['n_neg']} negative" if level == 'patient' else ''))
            a.plot(m['fpr'], m['tpr'], color=colr[key], lw=2, label=lab_txt)
        a.plot([0, 1], [0, 1], 'k--', lw=1, label='Chance')
        a.set(xlabel='1 − Specificity', ylabel='Sensitivity', xlim=(0, 1), ylim=(0, 1.02))
        a.set_title(title, fontweight='bold', loc='left')
        a.grid(alpha=0.3)
        a.legend(loc='lower right', fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'external_validation_roc_en.png'), dpi=300, bbox_inches='tight')
    fig.savefig(os.path.join(out, 'external_validation_roc_en.svg'), format='svg', bbox_inches='tight')
    plt.close(fig)


# ============================================================================
# BLOCK 18 - STAGE `leakage`: PATIENT-LEVEL DATA LEAKAGE EXPERIMENT
# ---------------------------------------------------------------------------
# Adjacent CT slices of one patient are almost identical, so splitting at slice
# level lets the test set contain near-duplicates of training images. The same
# EfficientNet-B0 / raw-DICOM / training protocol is run twice on the same
# slices:
#   patient_split : the patient-level split of the `splits` stage (identical to
#                   the benchmark run `dicom_clean_efficientnet_b0`, which is
#                   re-used if it exists);
#   slice_split   : the slice-level random split `split_leaked`.
# The stage prints how many test patients also have slices in the training set
# and compares the resulting AUCs.
# NOTE: the two runs reported in the paper were trained earlier with the same
# idea but before this script was unified; their training script is not part of
# this file, so re-running this stage will give the same qualitative gap
# (leaky >> clean) but not the identical AUC values.
# ============================================================================
def stage_leakage(args):
    csv = os.path.join(P.split_dir, 'zpos_mapping_leaked.csv')
    dfl = pd.read_csv(csv)
    for col, label in (('split', 'patient-level split'), ('split_leaked', 'slice-level split ')):
        tr = set(dfl[dfl[col] == 'train']['StudyInstanceUID'])
        te = set(dfl[dfl[col] == 'test']['StudyInstanceUID'])
        print(f"{label}: {len(te & tr)}/{len(te)} test patients also present in train")

    base = dict(get_datasets()['dicom_clean'])
    base['csv'] = csv
    reg = load_registry()
    names = {}
    if 'dicom_clean_efficientnet_b0' in reg:
        names['patient_split'] = 'dicom_clean_efficientnet_b0'
        print("Re-using benchmark run dicom_clean_efficientnet_b0 for the patient-level arm.")
    else:
        names['patient_split'] = 'leakage_efficientnet_b0_patient_split'
        run_experiment('efficientnet_b0', names['patient_split'], dict(base), split_col='split',
                       pretrained=not args.no_pretrained)
    names['slice_split'] = 'leakage_efficientnet_b0_slice_split'
    run_experiment('efficientnet_b0', names['slice_split'], dict(base), split_col='split_leaked',
                   pretrained=not args.no_pretrained)

    reg = load_registry()
    summary = {}
    for arm, nm in names.items():
        e = reg[nm]
        summary[arm] = {'experiment': nm, 'slice_auc': e['slice_auc'],
                        'patient_auc_max': e['results']['max']['auc'],
                        'patient_auc_top3': e['results']['top3']['auc'],
                        'patient_auc_top5': e['results']['top5']['auc']}
        print(f"{arm:<14} slice AUC {e['slice_auc']:.4f} | patient AUC (top-3) "
              f"{e['results']['top3']['auc']:.4f}")
    out = os.path.join(P.result_root, 'leakage_experiment')
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'leakage_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)


# ============================================================================
# BLOCK 19 - COMMAND-LINE INTERFACE
# ============================================================================
def build_parser():
    ap = argparse.ArgumentParser(
        description="Reference implementation of all experiments of the PE-detection benchmark paper.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Example:\n  python pe_benchmark_pipeline.py --base-dir /data/rsna train "
               "--model convnext_small --dataset masked_clean")
    ap.add_argument('--base-dir', default=os.environ.get('PE_BASE_DIR', os.getcwd()),
                    help='root directory; OUTPUT/ is created below it')
    ap.add_argument('--train-csv', help='RSNA train.csv restricted to the local studies')
    ap.add_argument('--dicom-root', help='RSNA DICOM root: <root>/<study>/<series>/<sop>.dcm')
    ap.add_argument('--nifti-masked-root',
                    help='lung-masked NIfTI root: <root>/<study>/<series>/volume_convex_masked.nii.gz')
    ap.add_argument('--nifti-orig-root',
                    help='optional original NIfTI root (<study>/<series>/volume.nii.gz); only used '
                         'to restrict the cohort in `splits`')
    ap.add_argument('--external-root',
                    help='folder with fumpe_region/, cadpe_region/ and the two *_slice_emboli.csv')
    ap.add_argument('--epochs', type=int, help='DEBUG ONLY: override the number of epochs')
    ap.add_argument('--steps-per-epoch', type=int, help='DEBUG ONLY: override steps per epoch')
    sub = ap.add_subparsers(dest='stage', required=True, metavar='STAGE')

    def add(name, fn, help_):
        p = sub.add_parser(name, help=help_)
        p.set_defaults(func=fn)
        return p

    p = add('lung-mask', stage_lung_mask, 'lung segmentation -> convex hull -> volume_convex_masked.nii.gz')
    p.add_argument('--cpu', action='store_true', help='run lungmask on the CPU')
    p.add_argument('--keep-intermediate', action='store_true',
                   help='also save lung_mask and convex_mask NIfTI files under OUTPUT/lung_mask')
    p.add_argument('--max-series', type=int, help='DEBUG ONLY: process the first N series')
    add('splits', stage_splits, 'patient-level split + slice table + leaky split')
    add('npy-masked', stage_npy_masked, 'masked NIfTI -> slice .npy')
    add('npy-dicom', stage_npy_dicom, 'DICOM -> slice .npy')
    add('crop320', stage_crop320, 'trim + bounding-box crop + 320x320 resize')
    p = add('train', stage_train, 'train/validate/test one (model, dataset) pair')
    p.add_argument('--model', required=True, choices=list(MODEL_REGISTRY))
    p.add_argument('--dataset', required=True, choices=list(DATASET_NAMES))
    p.add_argument('--no-pretrained', action='store_true', help='random init (smoke tests only)')
    p = add('train-all', stage_train_all, 'all 21 benchmark runs')
    p.add_argument('--no-pretrained', action='store_true')
    p = add('summarize', stage_summarize, 'benchmark tables and heat-map')
    p.add_argument('--aggregation', default='top3', choices=['max', 'top3', 'top5'])
    p = add('cache-logits', stage_cache_logits, 'cache val/test logits of the 7 models')
    p.add_argument('--models', nargs='+', choices=list(MODEL_REGISTRY))
    p = add('delong', stage_delong, '21 pairwise DeLong tests + bootstrap CIs')
    p.add_argument('--aggregation', default='max', choices=['max', 'top3', 'top5'])
    add('calibration', stage_calibration, 'raw / temperature / isotonic calibration')
    add('calib-diagnosis', stage_calib_diagnosis, 'slice- vs patient-level calibration diagnosis')
    add('efficiency', stage_efficiency, 'parameters, GFLOPs, latency, FPS')
    p = add('ablation-resolution', stage_ablation_resolution, 'input-size ablation')
    p.add_argument('--sizes', nargs='+', type=int, default=[224, 320, 384])
    p.add_argument('--no-pretrained', action='store_true')
    p = add('ablation-hu', stage_ablation_hu, 'HU-window ablation')
    p.add_argument('--windows', nargs='+', default=list(HU_WINDOWS), choices=list(HU_WINDOWS))
    p.add_argument('--no-pretrained', action='store_true')
    p = add('gradcam', stage_gradcam, 'Grad-CAM for TP/FP/FN/TN test patients')
    p.add_argument('--n-per-type', type=int, default=10)
    add('external', stage_external, 'FUMPE + CAD-PE external validation')
    p = add('leakage', stage_leakage, 'patient-level vs slice-level split experiment')
    p.add_argument('--no-pretrained', action='store_true')
    return ap


def main():
    global P
    args = build_parser().parse_args()
    P = Paths(os.path.abspath(args.base_dir), args.dicom_root, args.nifti_masked_root,
              args.nifti_orig_root, args.train_csv, args.external_root)
    P.make_dirs()
    if args.epochs:
        TRAIN_CFG['num_epochs'] = args.epochs
        print(f"[DEBUG] epochs overridden to {args.epochs}")
    if args.steps_per_epoch:
        TRAIN_CFG['steps_per_epoch'] = args.steps_per_epoch
        print(f"[DEBUG] steps/epoch overridden to {args.steps_per_epoch}")
    print(f"Stage: {args.stage} | base dir: {P.base} | device: {DEVICE}")
    t0 = time.time()
    args.func(args)
    print(f"\nStage '{args.stage}' finished in {(time.time() - t0) / 60:.1f} min")


if __name__ == '__main__':
    main()
