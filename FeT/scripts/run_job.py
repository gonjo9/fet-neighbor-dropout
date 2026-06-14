"""
Run a FeT training script with Windows shims, logging, and resume support.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def already_done(log_path: str) -> bool:
    if not os.path.isfile(log_path):
        return False
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        return "Done!" in f.read()[-12000:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--skip-if-done", action="store_true", default=True)
    parser.add_argument("script")
    parser.add_argument("script_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    log_path = args.log if os.path.isabs(args.log) else os.path.join(ROOT, args.log)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    if args.skip_if_done and already_done(log_path):
        print(f"SKIP {log_path}", flush=True)
        return
    # Retry failed partial runs (no Done!)
    if os.path.isfile(log_path):
        with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
            tail = f.read()[-4000:]
        if "EXIT_CODE=" in tail and "Done!" not in tail:
            print(f"RETRY failed partial: {log_path}", flush=True)

    script_path = args.script if os.path.isabs(args.script) else os.path.join(ROOT, args.script)
    py = os.path.join(ROOT, ".env", "Scripts", "python.exe")
    launcher = os.path.join(ROOT, "scripts", "_launch_train.py")
    cmd = [
        py, "-u", launcher, script_path, *args.script_args,
    ]
    print(f"RUN {log_path}", flush=True)
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as logf:
        rc = subprocess.run(cmd, cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT).returncode
    with open(log_path, "a", encoding="utf-8") as logf:
        logf.write(f"\nEXIT_CODE={rc}\nELAPSED_SEC={time.time() - t0:.1f}\n")
    if rc != 0:
        raise SystemExit(rc)


if __name__ == "__main__":
    main()
