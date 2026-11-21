"""Input-size ablation of masked ConvNeXt-Small (224/320/384; 512 = benchmark).

Runs the pipeline stage `ablation-resolution`; see `python scripts/06_ablation_resolution.py --help` for its options and README.md for the order of the steps.
"""
from _launcher import run_stage

if __name__ == "__main__":
    run_stage("ablation-resolution")
