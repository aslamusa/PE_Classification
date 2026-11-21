"""Quality filter, stratified patient-level 70/15/15 split (seed 42), DICOM z-order, central 90 % slice table.

Runs the pipeline stage `splits`; see `python scripts/02_make_patient_split.py --help` for its options and README.md for the order of the steps.
"""
from _launcher import run_stage

if __name__ == "__main__":
    run_stage("splits")
