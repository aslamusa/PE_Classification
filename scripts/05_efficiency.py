"""Parameters, GFLOPs, latency, throughput of the seven models.

Runs the pipeline stage `efficiency`; see `python scripts/05_efficiency.py --help` for its options and README.md for the order of the steps.
"""
from _launcher import run_stage

if __name__ == "__main__":
    run_stage("efficiency")
