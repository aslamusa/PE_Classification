"""EfficientNet-B0 with patient-level vs slice-level (leaky) split.

Runs the pipeline stage `leakage`; see `python scripts/08_leakage_experiment.py --help` for its options and README.md for the order of the steps.
"""
from _launcher import run_stage

if __name__ == "__main__":
    run_stage("leakage")
