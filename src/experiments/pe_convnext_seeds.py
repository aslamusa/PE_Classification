"""
Repeat the lung-masked ConvNeXt-Small run with different random seeds (run-to-run variance).

Wrapper around pe_benchmark_pipeline.py, which is NOT modified. Split (hasta_split.csv), loss, sampler,
optimiser, schedule, early stopping and HU window are identical to the main run; only the seed of
Python / NumPy / PyTorch (weight init of the head, sampler draws, augmentation, dropout) changes.
Outputs: OUTPUT/results/masked_clean_convnext_small_seed<N>/, OUTPUT/checkpoints/best_..._seed<N>.pth

Usage:
    python pe_convnext_seeds.py --base-dir <BASE> --seeds 1 2 3
"""
import os
import sys
import argparse
import importlib.util

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("pe", os.path.join(HERE, "..", "pe_benchmark_pipeline.py"))
pe = importlib.util.module_from_spec(spec)
sys.modules["pe"] = pe
spec.loader.exec_module(pe)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--epochs", type=int, help="DEBUG ONLY")
    ap.add_argument("--steps-per-epoch", type=int, help="DEBUG ONLY")
    args = ap.parse_args()

    pe.TRAIN_CFG["num_workers"] = args.num_workers
    pe.P = pe.Paths(os.path.abspath(args.base_dir))
    pe.P.make_dirs()
    if args.epochs:
        pe.TRAIN_CFG["num_epochs"] = args.epochs
    if args.steps_per_epoch:
        pe.TRAIN_CFG["steps_per_epoch"] = args.steps_per_epoch

    _orig_set_seed = pe.set_seed
    for sd in args.seeds:
        pe.set_seed = lambda seed=sd, _f=_orig_set_seed: _f(seed)      # run_experiment calls set_seed() without args
        pe.TRAIN_CFG["random_seed"] = sd
        pe.run_experiment("convnext_small", f"masked_clean_convnext_small_seed{sd}",
                          dict(pe.get_datasets()["masked_clean"]), extra={"seed": sd})


if __name__ == "__main__":
    main()
