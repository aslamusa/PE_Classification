"""Train / validate / test one (model, preprocessing) pair.

Runs the pipeline stage `train`; see `python scripts/04_train.py --help` for its options and README.md for the order of the steps.
"""
from _launcher import run_stage

if __name__ == "__main__":
    run_stage("train")
