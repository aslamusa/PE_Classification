"""All pairwise DeLong tests and bootstrap confidence intervals of the seven masked models.

Runs the pipeline stage `delong`; see `python scripts/05_delong.py --help` for its options and README.md for the order of the steps.
"""
from _launcher import run_stage

if __name__ == "__main__":
    run_stage("delong")
