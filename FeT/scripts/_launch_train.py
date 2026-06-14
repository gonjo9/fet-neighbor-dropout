"""Child launcher: apply Windows shims then run train script."""
import runpy
import sys

import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from scripts.win_compat import patch_os_uname

patch_os_uname()

import torch
import src.utils.BasicUtils as bu

_orig = bu.get_device_from_gpu_id


def _patched(gpu_id):
    if gpu_id is not None and gpu_id < 0:
        return torch.device("cpu")
    return _orig(gpu_id)


bu.get_device_from_gpu_id = _patched

script = sys.argv[1]
sys.argv = [script] + sys.argv[2:]
runpy.run_path(script, run_name="__main__")
