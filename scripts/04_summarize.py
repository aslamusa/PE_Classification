"""Collect the benchmark runs into tables and a model x preprocessing heat-map.

Runs the pipeline stage `summarize`; see `python scripts/04_summarize.py --help` for its options and README.md for the order of the steps.
"""
from _launcher import run_stage

if __name__ == "__main__":
    run_stage("summarize")
