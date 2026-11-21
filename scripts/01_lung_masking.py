"""Lung segmentation (lungmask R231) -> slice-wise convex hull -> masked CT volume.

Runs the pipeline stage `lung-mask`; see `python scripts/01_lung_masking.py --help` for its options and README.md for the order of the steps.
"""
from _launcher import run_stage

if __name__ == "__main__":
    run_stage("lung-mask")
