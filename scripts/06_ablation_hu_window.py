"""HU-window ablation of masked ConvNeXt-Small.

Runs the pipeline stage `ablation-hu`; see `python scripts/06_ablation_hu_window.py --help` for its options and README.md for the order of the steps.
"""
from _launcher import run_stage

if __name__ == "__main__":
    run_stage("ablation-hu")
