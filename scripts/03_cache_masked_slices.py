"""Lung-masked NIfTI volumes -> one raw-HU .npy per slice.

Runs the pipeline stage `npy-masked`; see `python scripts/03_cache_masked_slices.py --help` for its options and README.md for the order of the steps.
"""
from _launcher import run_stage

if __name__ == "__main__":
    run_stage("npy-masked")
