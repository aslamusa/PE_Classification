"""Raw DICOM slices -> one raw-HU .npy per slice (RescaleSlope/Intercept applied).

Runs the pipeline stage `npy-dicom`; see `python scripts/03_cache_dicom_slices.py --help` for its options and README.md for the order of the steps.
"""
from _launcher import run_stage

if __name__ == "__main__":
    run_stage("npy-dicom")
