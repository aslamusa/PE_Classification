"""Grad-CAM for TP / FP / FN / TN test patients.

Runs the pipeline stage `gradcam`; see `python scripts/07_gradcam.py --help` for its options and README.md for the order of the steps.
"""
from _launcher import run_stage

if __name__ == "__main__":
    run_stage("gradcam")
