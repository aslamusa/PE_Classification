# Deep Learning Benchmark for Pulmonary Embolism Detection on CTPA

This repository contains the implementation and experimental resources for a patient-level benchmark of deep learning approaches for pulmonary embolism (PE) detection using CT pulmonary angiography (CTPA).

The study investigates how model architecture, image preprocessing, input resolution, calibration, and evaluation protocols affect the reliability of automated PE classification. Rather than introducing a new network architecture, this work provides a controlled comparison of established CNN and Transformer models under a consistent patient-level evaluation protocol.

## Key Features

- **Architecture Benchmarking:** Comparison of five convolutional neural networks (CNNs) and two Transformer architectures.
- **Lung Masking:** Investigation of convex-hull-based lung masking and its effect on classification performance.
- **Input Resolution Analysis:** Evaluation of different image resolutions, including 224, 320, 384, and 512 pixels.
- **Calibration Assessment:** Evaluation of raw predictions and post-hoc calibration methods, including temperature scaling, Platt scaling, and isotonic regression.
- **External Validation:** Evaluation of selected models on the FUMPE and CAD-PE datasets without retraining or fine-tuning.
- **Data Leakage Analysis:** Investigation of the impact of slice-level data splitting compared with patient-level partitioning.
- **Model Interpretability:** Grad-CAM-based visual analysis of model predictions.
- **Computational Efficiency:** Comparison of model parameters, computational complexity, inference latency, and throughput.

## Evaluated Architectures

The benchmark includes the following architectures:

- EfficientNet-B0
- ResNet-50
- DenseNet-121
- EfficientNetV2-S
- Swin-Tiny
- FocalNet-Small
- ConvNeXt-Small

## Datasets

The experiments use three publicly available datasets:

- **RSNA-STR Pulmonary Embolism CT (RSPECT):** Main dataset for training, validation, and patient-level testing.
- **FUMPE:** External validation dataset.
- **CAD-PE:** External validation dataset.

All datasets remain subject to their respective providers' data access and usage terms. This repository does not redistribute the original medical imaging data.

## Main Findings

The experiments indicate that:

- Lung masking consistently improves patient-level AUC across the evaluated model configurations.
- ConvNeXt-Small with lung-masked 512 × 512 images achieves the highest benchmark AUC, with a mean AUC of approximately 0.910 across four random seeds.
- Higher input resolutions substantially improve the performance of the evaluated Transformer architectures.
- Patient-level calibration is important because raw aggregated model scores can be overconfident.
- Slice-level data splitting can substantially inflate evaluation performance compared with patient-level splitting.

## Reproducibility

This repository is intended to provide the code, model configurations, trained weights, and experimental resources required to reproduce the reported results.

Please refer to the corresponding publication for the complete methodology, experimental settings, and statistical analyses.

## Citation

If you use this repository in your research, please cite the associated publication. The full citation and DOI will be added after publication.

## Disclaimer

This repository is intended for academic and research purposes only. The models are experimental and are not intended to replace professional radiological assessment or clinical decision-making.
