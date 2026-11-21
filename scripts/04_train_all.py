"""Run all 21 (model, preprocessing) pairs of the benchmark.

Runs the pipeline stage `train-all`; see `python scripts/04_train_all.py --help` for its options and README.md for the order of the steps.
"""
from _launcher import run_stage

if __name__ == "__main__":
    run_stage("train-all")
