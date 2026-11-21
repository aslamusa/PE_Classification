"""Inference-only validation of masked ConvNeXt-Small on FUMPE and CAD-PE.

Runs the pipeline stage `external`; see `python scripts/07_external_validation.py --help` for its options and README.md for the order of the steps.
"""
from _launcher import run_stage

if __name__ == "__main__":
    run_stage("external")
