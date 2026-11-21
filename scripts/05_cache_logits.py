"""One inference pass per masked model; slice logits are cached.

Runs the pipeline stage `cache-logits`; see `python scripts/05_cache_logits.py --help` for its options and README.md for the order of the steps.
"""
from _launcher import run_stage

if __name__ == "__main__":
    run_stage("cache-logits")
