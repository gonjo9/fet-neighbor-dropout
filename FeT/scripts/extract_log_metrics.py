"""Parse FeT training logs and emit JSON metrics."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def parse_log(path: str) -> dict:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    done = "Done!" in text[-12000:]
    best = re.findall(
        r"Best epoch: (\d+), Train Score: ([\d.eE+-]+), Val Score: ([\d.eE+-]+), Test Score: ([\d.eE+-]+)",
        text,
    )
    elapsed = re.search(r"ELAPSED_SEC=([\d.]+)", text)
    exit_code = re.search(r"EXIT_CODE=(\d+)", text)
    result = {
        "log": os.path.relpath(path, ROOT).replace("\\", "/"),
        "done": done,
        "best_epoch": int(best[-1][0]) if best else None,
        "train_score": float(best[-1][1]) if best else None,
        "val_score": float(best[-1][2]) if best else None,
        "test_score": float(best[-1][3]) if best else None,
        "elapsed_sec": float(elapsed.group(1)) if elapsed else None,
        "exit_code": int(exit_code.group(1)) if exit_code else None,
    }
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("logs", nargs="+", help="log file paths (relative to FeT root or absolute)")
    p.add_argument("-o", "--output", help="write JSON array to file")
    args = p.parse_args()

    rows = []
    for log in args.logs:
        path = log if os.path.isabs(log) else os.path.join(ROOT, log)
        if not os.path.isfile(path):
            rows.append({"log": log, "done": False, "error": "missing"})
            continue
        rows.append(parse_log(path))

    out = json.dumps(rows, indent=2, ensure_ascii=False)
    if args.output:
        out_path = args.output if os.path.isabs(args.output) else os.path.join(ROOT, args.output)
        os.makedirs(os.path.dirname(out_path) or ROOT, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(out)
    else:
        print(out)


if __name__ == "__main__":
    main()
