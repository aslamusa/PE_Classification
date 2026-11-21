"""Shared launcher of the stage scripts.

Every stage script of this folder runs ONE stage of ``src/pe_benchmark_pipeline.py``. The scripts only
fix the stage name, so that the stages can be started under a descriptive file name. Arguments are
exactly those of the pipeline: global options (``--base-dir`` ...) and stage options can be given in any
order here; they are sorted into the order the pipeline's parser expects.

    python scripts/04_train.py --base-dir /data/pe --model convnext_small --dataset masked_clean
is identical to
    python src/pe_benchmark_pipeline.py --base-dir /data/pe train --model convnext_small --dataset masked_clean
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

# options defined on the top-level parser of the pipeline; each takes one value
GLOBAL_OPTS = {"--base-dir", "--train-csv", "--dicom-root", "--nifti-orig-root",
               "--nifti-masked-root", "--external-root", "--epochs", "--steps-per-epoch"}


def run_stage(stage):
    argv, glob, rest, i = sys.argv[1:], [], [], 0
    while i < len(argv):
        a = argv[i]
        if a.split("=", 1)[0] in GLOBAL_OPTS:
            glob.append(a)
            if "=" not in a and i + 1 < len(argv):
                glob.append(argv[i + 1])
                i += 1
        else:
            rest.append(a)
        i += 1
    sys.argv = [sys.argv[0]] + glob + [stage] + rest
    import pe_benchmark_pipeline as pipeline
    pipeline.main()
