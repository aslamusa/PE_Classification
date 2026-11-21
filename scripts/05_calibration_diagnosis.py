"""Slice-level vs patient-level calibration of ConvNeXt-Small.

Runs the pipeline stage `calib-diagnosis`; see `python scripts/05_calibration_diagnosis.py --help` for its options and README.md for the order of the steps.
"""
from _launcher import run_stage

if __name__ == "__main__":
    run_stage("calib-diagnosis")
