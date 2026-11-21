"""Masked slices -> lung bounding-box crop -> 320x320 ("masked_crop320" variant).

Runs the pipeline stage `crop320`; see `python scripts/03_crop320.py --help` for its options and README.md for the order of the steps.
"""
from _launcher import run_stage

if __name__ == "__main__":
    run_stage("crop320")
