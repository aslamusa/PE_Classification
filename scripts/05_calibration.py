"""Raw / temperature / isotonic calibration, Brier score, ECE.

Runs the pipeline stage `calibration`; see `python scripts/05_calibration.py --help` for its options and README.md for the order of the steps.
"""
from _launcher import run_stage

if __name__ == "__main__":
    run_stage("calibration")
