"""
Step 0 baseline runner — upstream hyperparameters from src/script/run_scale.sh.
Does not modify FeT source; applies Windows os.uname shim only.
"""
from __future__ import annotations

import argparse
import os
import runpy
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from scripts.win_compat import patch_os_uname  # noqa: E402

patch_os_uname()


def patch_cpu_gpu_id():
    """README documents -g -1 for CPU; upstream helper expects None instead."""
    import torch
    import src.utils.BasicUtils as bu

    _orig = bu.get_device_from_gpu_id

    def _patched(gpu_id):
        if gpu_id is not None and gpu_id < 0:
            return torch.device("cpu")
        return _orig(gpu_id)

    bu.get_device_from_gpu_id = _patched

DATASET_META = {
    "gisette": {"n_classes": 2},
    "mnist": {"n_classes": 10},
}

# run_scale.sh FeT flags (synthetic scale experiments)
FET_SCALE_ARGS = [
    "--knn-k", "100",
    "-nh", "1",
    "-ded", "200",
    "-ked", "200",
    "-nlb", "1",
    "-nab", "1",
    "--dropout", "0.0",
    "--party-dropout", "0.6",
    "-paf", "1",
]


def build_argv(script: str, args: argparse.Namespace) -> list[str]:
    meta = DATASET_META[args.dataset]
    argv = [
        os.path.join(ROOT, "src", "script", f"{script}.py"),
        "-d", args.dataset,
        "-m", "acc",
        "-c", str(meta["n_classes"]),
        "-p", str(args.parties),
        "-s", str(args.seed),
        "-w", "100",
        "--key-noise", str(args.key_noise),
        "-g", str(args.gpu),
    ]
    if args.epochs is not None:
        argv.extend(["-e", str(args.epochs)])
    if script == "train_fet":
        argv.extend(FET_SCALE_ARGS)
    return argv


def main():
    parser = argparse.ArgumentParser(description="Step 0 FeT baseline (upstream settings)")
    parser.add_argument("--solo", action="store_true", help="run train_solo instead of train_fet")
    parser.add_argument("-d", "--dataset", choices=DATASET_META.keys(), default="gisette")
    parser.add_argument("-p", "--parties", type=int, default=10)
    parser.add_argument("-s", "--seed", type=int, default=0)
    parser.add_argument("-g", "--gpu", type=int, default=-1, help="-1 for CPU")
    parser.add_argument("--key-noise", type=float, default=0.05)
    parser.add_argument("-e", "--epochs", type=int, default=None)
    parser.add_argument("--smoke", action="store_true", help="2 epochs quick pipeline check")
    args = parser.parse_args()
    if args.smoke:
        args.epochs = 2

    patch_cpu_gpu_id()
    script = "train_solo" if args.solo else "train_fet"
    sys.argv = build_argv(script, args)
    print("Running:", " ".join(sys.argv[1:]), flush=True)
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
