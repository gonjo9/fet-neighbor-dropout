"""Analyze active FeT logs: health + whether the run is worth completing."""
from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import sys
from datetime import datetime

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PAPER = os.path.dirname(ROOT)
MD = os.path.join(PAPER, "專題進度統整.md")

# Step 0 驗收參考（acc 為 0–1；RMSE 越低越好）
EXPECT = {
    "mnist_fet": {
        "metric": "acc", "task": "multi-cls", "parties": 10,
        "early_test_min": 0.80,   # epoch 0–2 合理下限
        "mid_test_min": 0.85,     # epoch 5+ 若仍低於此需 WATCH
        "final_test_hint": 0.90,    # 跑完後合理量級（非硬門檻）
        "ref_note": "10-class MNIST fuzzy p=10；論文 Figure 7 定性趨勢，不必逐點對表",
    },
    "mnist_solo": {
        "metric": "acc", "task": "multi-cls",
        "early_test_min": 0.90,
        "final_test_hint": 0.95,
        "ref_note": "Solo 應明顯快於 FeT、acc 通常更高",
    },
    "gisette_fet": {
        "metric": "acc", "task": "bin-cls",
        "early_test_min": 0.93,
        "final_test_hint": 0.94,
        "ref_note": "§3.2 baseline FeT 平均 95.38%",
    },
    "house_fet": {"metric": "rmse", "task": "reg", "good_max": 5000, "ref_note": "real RMSE 量級合理即可"},
    "taxi_fet": {"metric": "rmse", "task": "reg", "good_max": 50, "ref_note": "taxi epochs=50"},
    "hdb_fet": {"metric": "rmse", "task": "reg", "good_max": 5000, "ref_note": "real RMSE 量級合理即可"},
}


def parse_job_key(log_rel: str) -> str | None:
    name = os.path.basename(log_rel)
    if m := re.match(r"mnist_fet_", name):
        return "mnist_fet"
    if m := re.match(r"mnist_solo_", name):
        return "mnist_solo"
    if m := re.match(r"gisette_fet_", name):
        return "gisette_fet"
    if m := re.match(r"house_fet_", name):
        return "house_fet"
    if m := re.match(r"taxi_fet_", name):
        return "taxi_fet"
    if m := re.match(r"hdb_fet_", name):
        return "hdb_fet"
    if "phase1" in log_rel and "gisette_fet" in name:
        return "gisette_fet"
    if "phase2" in log_rel and "gisette_fet" in name:
        return "gisette_fet"
    return None


def latest_active_log() -> str | None:
    patterns = ["out/step0_b/*.log", "out/step0_c/*.log", "out/phase1/*.log", "out/phase2/*.log"]
    candidates = []
    for pat in patterns:
        for path in glob.glob(os.path.join(ROOT, pat.replace("/", os.sep))):
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                if "Done!" in f.read()[-8000:]:
                    continue
            candidates.append((os.path.getmtime(path), path))
    return max(candidates)[1] if candidates else None


def parse_epochs(text: str) -> list[dict]:
    rows = []
    for m in re.finditer(
        r"Best epoch: (\d+), Train Score: ([\d.eE+-]+), Val Score: ([\d.eE+-]+), Test Score: ([\d.eE+-]+)",
        text,
    ):
        rows.append({
            "epoch": int(m.group(1)),
            "train": float(m.group(2)),
            "val": float(m.group(3)),
            "test": float(m.group(4)),
        })
    # dedupe by epoch keeping last
    by_ep = {r["epoch"]: r for r in rows}
    return [by_ep[k] for k in sorted(by_ep)]


def estimate_eta(epochs_done: int, total_epochs: int, log_path: str) -> str | None:
    if epochs_done <= 0:
        return None
    age = datetime.now().timestamp() - os.path.getmtime(log_path)
    # rough: use file age / completed epochs
    per_epoch = age / max(epochs_done, 1)
    remain = (total_epochs - epochs_done) * per_epoch
    h, rem = divmod(int(remain), 3600)
    m = rem // 60
    return f"~{h}h{m}m（粗估 {total_epochs} epochs）"


def assess_worth(result: dict, epochs: list[dict], job_key: str | None) -> dict:
    """Return verdict: CONTINUE | WATCH | STOP with human-readable reasons."""
    spec = EXPECT.get(job_key or "", {})
    verdict = "CONTINUE"
    reasons: list[str] = []
    warnings: list[str] = []

    if not epochs:
        if result.get("last_epoch") is not None:
            reasons.append(f"epoch {result['last_epoch']} 進行中，尚無完整 Best epoch 行 — 太早判斷，先觀察")
        else:
            warnings.append("尚無 epoch 完成紀錄")
            verdict = "WATCH"
        result["worth"] = {"verdict": verdict, "reasons": reasons, "warnings": warnings}
        return result

    latest = epochs[-1]
    result["epochs_summary"] = epochs[-3:]  # last up to 3

    # 1) 趨勢：test/val 是否改善
    if len(epochs) >= 2:
        d_test = latest["test"] - epochs[-2]["test"]
        d_val = latest["val"] - epochs[-2]["val"]
        if d_test >= 0 and d_val >= 0:
            reasons.append(f"epoch {latest['epoch']}: test {latest['test']:.2%}（Δ{d_test:+.2%}）val 同步上升 — 正常學習")
        elif d_test < -0.02 and d_val < -0.02:
            warnings.append(f"連續惡化：test Δ{d_test:+.2%} val Δ{d_val:+.2%}")
            verdict = "WATCH"
        else:
            reasons.append(f"epoch {latest['epoch']}: test {latest['test']:.2%}（Δ{d_test:+.2%}）— 早期波動可接受")

    # 2) 過擬合訊號
    gap = latest["train"] - latest["val"]
    if gap > 0.15 and len(epochs) >= 2 and latest["test"] < epochs[-2]["test"]:
        warnings.append(f"train-val gap {gap:.2%} 且 test 下降 — 過擬合早期徵兆（gisette/MNIST 常見，先 WATCH）")
        if verdict == "CONTINUE":
            verdict = "WATCH"
    elif gap > 0.05:
        reasons.append(f"train {latest['train']:.2%} vs val {latest['val']:.2%} — gap 正常範圍")

    # 3) 量級 sanity check
    if spec.get("metric") == "acc":
        early_min = spec.get("early_test_min", 0)
        if latest["epoch"] <= 2 and latest["test"] >= early_min:
            reasons.append(f"早期 test {latest['test']:.2%} >= 參考下限 {early_min:.0%} — 量級合理")
        elif latest["epoch"] <= 2 and latest["test"] < early_min:
            warnings.append(f"早期 test {latest['test']:.2%} < 參考 {early_min:.0%} — 偏低但 MNIST 10-class 可能仍會後期上升")
            verdict = "WATCH"
        mid_min = spec.get("mid_test_min")
        if mid_min and latest["epoch"] >= 5 and latest["test"] < mid_min:
            warnings.append(f"epoch>=5 但 test {latest['test']:.2%} < {mid_min:.0%} — 可能不值得跑滿 100 epochs")
            verdict = "WATCH"
        if spec.get("ref_note"):
            reasons.append(spec["ref_note"])
    elif spec.get("metric") == "rmse":
        reasons.append(f"test RMSE={latest['test']:.4f}（{spec.get('ref_note', 'real 資料')}）")

    # 4) 效率：是否卡死
    if result.get("progress"):
        reasons.append(f"batch 進度 {result['progress']} — 未卡死")

    # 5) Step 0 目的：驗證流程可信，非追最高 acc
    if job_key and job_key.startswith(("mnist_", "gisette_")):
        reasons.append("Step 0 目的=流程可跑通+趨勢合理；即使後期過擬合也應跑完以對照論文行為")

    # STOP 僅在硬條件
    if result["status"] in ("FAILED", "ERROR"):
        verdict = "STOP"
        warnings.append("技術失敗，不值得繼續同一設定")
    elif not result.get("gpu_python") and not result["done"]:
        verdict = "STOP"
        warnings.append("GPU 上無 python — 可能已 crash 但未寫入錯誤")

    result["worth"] = {
        "verdict": verdict,
        "reasons": reasons,
        "warnings": warnings,
        "latest_test": latest["test"],
        "latest_epoch": latest["epoch"],
    }
    return result


def check_log(path: str) -> dict:
    size = os.path.getsize(path)
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    tail = text[-12000:]
    rel = os.path.relpath(path, ROOT).replace("\\", "/")
    job_key = parse_job_key(rel)

    result = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "log": rel,
        "job": job_key,
        "size_bytes": size,
        "done": "Done!" in tail,
        "exit_code": None,
        "errors": [],
        "status": "OK",
        "progress": None,
        "gpu": None,
    }

    if m := re.search(r"EXIT_CODE=(\d+)", tail):
        result["exit_code"] = int(m.group(1))
    if re.search(r"Traceback \(most recent call last\)", tail):
        result["errors"].append("Traceback")
    if re.search(r"CUDA out of memory", tail) and "Done!" not in tail:
        result["errors"].append("OOM")

    if prog := re.findall(r"(\d+)%\|[^\n]*\| (\d+)/(\d+)", tail):
        pct, cur, total = prog[-1]
        result["progress"] = f"{pct}% ({cur}/{total})"
    if epoch := re.findall(r"Epoch: (\d+),", tail):
        result["last_epoch"] = int(epoch[-1])

    epochs = parse_epochs(text)
    total_epochs = 100
    if m := re.search(r"-e[\s\"]+(\d+)", " ".join(open(os.path.join(ROOT, "scripts", "experiment_queue.json"), encoding="utf-8").read() if os.path.isfile(os.path.join(ROOT, "scripts", "experiment_queue.json")) else "")):
        total_epochs = int(m.group(1))
    if epochs:
        result["eta"] = estimate_eta(len(epochs), total_epochs, path)

    if result["done"]:
        result["status"] = "DONE"
    elif result["exit_code"] not in (None, 0):
        result["status"] = "FAILED"
    elif result["errors"]:
        result["status"] = "ERROR"
    elif size < 500:
        result["status"] = "WARN"

    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=10,
        ).strip()
        util, mem = out.split(", ")
        result["gpu"] = f"{util}%, {mem} MiB"
        py = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
            text=True, timeout=10,
        )
        result["gpu_python"] = "python" in py.lower()
    except Exception as e:
        result["gpu"] = str(e)

    result = assess_worth(result, epochs, job_key)
    return result


def append_monitor_note(result: dict) -> None:
    if not os.path.isfile(MD):
        return
    w = result.get("worth", {})
    verdict = w.get("verdict", result["status"])
    line1 = (
        f"- `{result['time']}` **{verdict}** `{result['log']}`"
        + (f" epoch={w.get('latest_epoch')}" if w.get("latest_epoch") is not None else "")
        + (f" test={w.get('latest_test', 0):.2%}" if w.get("latest_test") is not None else "")
        + (f" | {result.get('progress', '')}" if result.get("progress") else "")
        + (f" | GPU {result.get('gpu', '')}" if result.get("gpu") else "")
        + (f" | ETA {result.get('eta')}" if result.get("eta") else "")
    )
    line2 = "  - " + "；".join(w.get("reasons", [])[:3]) if w.get("reasons") else ""
    line3 = "  - ⚠ " + "；".join(w.get("warnings", [])) if w.get("warnings") else ""
    block_body = "\n".join(x for x in [line1, line2, line3] if x)
    block = f"<!-- LOG_MONITOR -->\n{block_body}\n<!-- /LOG_MONITOR -->"
    with open(MD, "r", encoding="utf-8") as f:
        text = f.read()
    text = re.sub(r"<!-- LOG_MONITOR -->.*?<!-- /LOG_MONITOR -->", block, text, count=1, flags=re.S)
    with open(MD, "w", encoding="utf-8") as f:
        f.write(text)


def main():
    path = latest_active_log()
    if path is None:
        print(json.dumps({"status": "IDLE"}, ensure_ascii=False))
        return
    result = check_log(path)
    append_monitor_note(result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result.get("worth", {}).get("verdict") == "STOP":
        sys.exit(1)
    if result.get("worth", {}).get("verdict") == "WATCH":
        sys.exit(2)


if __name__ == "__main__":
    main()
