"""Refresh experiment tables in 專題進度統整.md from FeT/out logs."""
from __future__ import annotations

import glob
import json
import os
import re
import sys
from datetime import datetime

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PAPER = os.path.dirname(ROOT)
MD = os.path.join(PAPER, "專題進度統整.md")

sys.path.insert(0, os.path.dirname(__file__))
from extract_log_metrics import parse_log  # noqa: E402


def pct(score: float | None) -> str:
    if score is None:
        return ""
    return f"{score * 100:.2f}%"


def rmse(score: float | None) -> str:
    if score is None:
        return ""
    return f"{score:.4f}"


def sec(s: float | None) -> str:
    if s is None:
        return ""
    return f"{int(s)} s"


def collect(pattern: str) -> list[dict]:
    paths = sorted(glob.glob(os.path.join(ROOT, pattern.replace("/", os.sep))))
    return [parse_log(p) for p in paths]


def table_step0_b(rows: list[dict]) -> str:
    by_seed: dict[int, dict[str, dict]] = {}
    for r in rows:
        m = re.search(r"mnist_(fet|solo)_p10_s(\d+)_", r["log"])
        if not m:
            continue
        mode, seed = m.group(1), int(m.group(2))
        by_seed.setdefault(seed, {})[mode] = r
    lines = [
        "| seed | FeT test acc | Solo test acc | FeT 耗時 | Solo 耗時 | FeT log | Solo log |",
        "|------|--------------|---------------|----------|-----------|---------|----------|",
    ]
    fet_scores, solo_scores = [], []
    for seed in range(5):
        fet = by_seed.get(seed, {}).get("fet", {})
        solo = by_seed.get(seed, {}).get("solo", {})
        if fet.get("test_score") is not None:
            fet_scores.append(fet["test_score"])
        if solo.get("test_score") is not None:
            solo_scores.append(solo["test_score"])
        lines.append(
            f"| {seed} | {pct(fet.get('test_score'))} | {pct(solo.get('test_score'))} | "
            f"{sec(fet.get('elapsed_sec'))} | {sec(solo.get('elapsed_sec'))} | "
            f"`{fet.get('log', '')}` | `{solo.get('log', '')}` |"
        )
    avg_fet = sum(fet_scores) / len(fet_scores) if fet_scores else None
    avg_solo = sum(solo_scores) / len(solo_scores) if solo_scores else None
    lines.append(f"| **平均** | **{pct(avg_fet)}** | **{pct(avg_solo)}** | — | — | — | — |")
    return "\n".join(lines)


def table_step0_c(rows: list[dict]) -> str:
    datasets = ["house", "taxi", "hdb"]
    by_ds: dict[str, dict[int, dict]] = {d: {} for d in datasets}
    for r in rows:
        m = re.search(r"(house|taxi|hdb)_fet_s(\d+)_", r["log"])
        if not m:
            continue
        by_ds[m.group(1)][int(m.group(2))] = r
    lines = [
        "| 資料集 | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | 平均 | 日誌目錄 |",
        "|--------|--------|--------|--------|--------|--------|------|----------|",
    ]
    for ds in datasets:
        scores = []
        cells = []
        for seed in range(5):
            r = by_ds[ds].get(seed, {})
            sc = r.get("test_score")
            if sc is not None:
                scores.append(sc)
            cells.append(rmse(sc) if sc is not None else "")
        avg = sum(scores) / len(scores) if scores else None
        lines.append(
            f"| {ds} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | {cells[4]} | "
            f"{rmse(avg)} | `out/step0_c/{ds}_fet_s{{seed}}_gpu0.log` |"
        )
    return "\n".join(lines)


def table_phase1(rows: list[dict]) -> str:
    lines = [
        "| seed | Phase 0 test acc | Phase 1 test acc | Phase 0 耗時 | Phase 1 耗時 | log |",
        "|------|------------------|------------------|--------------|--------------|-----|",
    ]
    p0 = {
        0: 0.9550, 1: 0.9508, 2: 0.9575, 3: 0.9575, 4: 0.9483,
    }
    p0_t = {0: 6975, 1: 5194, 2: 3365, 3: 3115, 4: 3215}
    for r in sorted(rows, key=lambda x: x.get("log", "")):
        m = re.search(r"s(\d+)_", r["log"])
        if not m:
            continue
        seed = int(m.group(1))
        lines.append(
            f"| {seed} | {pct(p0.get(seed))} | {pct(r.get('test_score'))} | "
            f"{sec(p0_t.get(seed))} | {sec(r.get('elapsed_sec'))} | `{r.get('log', '')}` |"
        )
    return "\n".join(lines)


def parse_nd_tag(tag: str) -> str:
    mapping = {
        "0": "0", "005": "0.05", "05": "0.5",
        "01": "0.1", "02": "0.2", "03": "0.3",
    }
    return mapping.get(tag, f"0.{tag}")


def table_phase2(rows: list[dict]) -> str:
    lines = [
        "| neighbor_dropout | seed | test acc | best epoch | 耗時 | log |",
        "|------------------|------|----------|------------|------|-----|",
    ]
    for r in sorted(rows, key=lambda x: x.get("log", "")):
        m = re.search(r"gisette_fet_nd(\d+)_p10_s(\d+)_", r["log"])
        if not m:
            continue
        nd = parse_nd_tag(m.group(1))
        seed = m.group(2)
        lines.append(
            f"| {nd} | {seed} | {pct(r.get('test_score'))} | {r.get('best_epoch', '')} | "
            f"{sec(r.get('elapsed_sec'))} | `{r.get('log', '')}` |"
        )
    return "\n".join(lines)


def table_ablation(rows: list[dict]) -> str:
    """gisette p=10 ablation 彙總（nd=0 取自 §3.2 seed 0–2）。"""
    baseline = {0: 0.9550, 1: 0.9508, 2: 0.9575}
    by_nd: dict[str, list[float]] = {"0": [baseline[s] for s in range(3)]}
    for r in rows:
        m = re.search(r"gisette_fet_nd(\d+)_p10_s(\d+)_", r["log"])
        if not m or r.get("test_score") is None:
            continue
        nd = parse_nd_tag(m.group(1))
        by_nd.setdefault(nd, []).append(r["test_score"])
    lines = [
        "| neighbor_dropout | mean acc | std | n seeds | 狀態 |",
        "|------------------|----------|-----|---------|------|",
    ]
    optional = {"0.05", "0.5"}
    required = {"0", "0.1", "0.2", "0.3"}
    for nd in ("0", "0.05", "0.1", "0.2", "0.3", "0.5"):
        scores = by_nd.get(nd, [])
        if not scores:
            st = "⏸️ 選做" if nd in optional else "⬜ 待跑"
            lines.append(f"| {nd} | | | 0 | {st} |")
            continue
        mean = sum(scores) / len(scores)
        var = sum((x - mean) ** 2 for x in scores) / len(scores)
        std = var ** 0.5
        if nd in optional:
            done = "⏸️ 選做" if len(scores) < 3 else "✅"
        elif nd == "0.3":
            done = "✅" if len(scores) >= 3 else "⬜ -Supplement"
        else:
            done = "✅" if len(scores) >= 3 else "⬜"
        lines.append(
            f"| {nd} | {pct(mean)} | ±{std * 100:.2f}% | {len(scores)} | {done} |"
        )
    return "\n".join(lines)


def table_multi_dataset(p2: list[dict]) -> str:
    """跨資料集 baseline (nd=0) vs best nd（暫定 0.1）。"""
    best_nd = "0.1"
    best_tag = "01"
    datasets = [
        ("gisette", "syn", "acc", r"gisette_fet_nd(\d+)_p10_s(\d+)_", {0: 0.9550, 1: 0.9508, 2: 0.9575}),
        ("mnist", "syn", "acc", r"mnist_fet_nd(\d+)_p10_s(\d+)_", {}),
        ("house", "real", "rmse", r"house_fet_nd(\d+)_s(\d+)_", {}),
        ("taxi", "real", "rmse", r"taxi_fet_nd(\d+)_s(\d+)_", {}),
        ("hdb", "real", "rmse", r"hdb_fet_nd(\d+)_s(\d+)_", {}),
    ]
    lines = [
        "| 資料集 | 類型 | 指標 | nd=0 平均 | nd=0.1 平均 | Δ | 狀態 |",
        "|--------|------|------|-----------|-------------|---|------|",
    ]
    fmt = pct
    for ds, typ, metric, pat, hard_baseline in datasets:
        by_nd: dict[str, list[float]] = {"0": list(hard_baseline.values())}
        for r in p2:
            m = re.search(pat, r["log"])
            if not m or r.get("test_score") is None:
                continue
            nd = parse_nd_tag(m.group(1))
            by_nd.setdefault(nd, []).append(r["test_score"])
        b0 = by_nd.get("0", [])
        b1 = by_nd.get(best_nd, [])
        if metric == "rmse":
            fmt = rmse
        else:
            fmt = pct
        if not b0 and not b1:
            lines.append(f"| {ds} | {typ} | {metric} | | | | ⬜ 待跑 |")
            continue
        m0 = sum(b0) / len(b0) if b0 else None
        m1 = sum(b1) / len(b1) if b1 else None
        if m0 is not None and m1 is not None:
            delta = m1 - m0
            if metric == "acc":
                d_str = f"{delta * 100:+.2f}%"
            else:
                d_str = f"{delta:+.4f}"
        else:
            d_str = ""
        st = "✅" if b0 and b1 and len(b0) >= 3 and len(b1) >= 3 else "⬜ 部分/待跑"
        if ds == "gisette" and b0 and b1:
            st = "✅ gisette 完成" if len(b1) >= 3 else st
        lines.append(
            f"| {ds} | {typ} | {metric} | {fmt(m0)} | {fmt(m1)} | {d_str} | {st} |"
        )
    return "\n".join(lines)


def replace_block(text: str, name: str, content: str) -> str:
    pattern = rf"(<!-- {name} -->)(.*?)(<!-- /{name} -->)"
    repl = rf"\1\n{content}\n\3"
    if not re.search(pattern, text, flags=re.S):
        raise SystemExit(f"Marker <!-- {name} --> not found in {MD}")
    return re.sub(pattern, repl, text, count=1, flags=re.S)


def status_line(rows: list[dict], total: int, label: str) -> str:
    done = sum(1 for r in rows if r.get("done"))
    return f"- **{label}**：{done}/{total} jobs 完成（更新 {datetime.now():%Y-%m-%d %H:%M}）"


def main():
    b = collect("out/step0_b/*.log")
    c = collect("out/step0_c/*.log")
    p1 = collect("out/phase1/*.log")
    p2 = collect("out/phase2/*.log")

    with open(MD, "r", encoding="utf-8") as f:
        text = f.read()

    p2_g = [r for r in p2 if "gisette" in r.get("log", "")]
    p2_m = [r for r in p2 if "mnist" in r.get("log", "")]
    p2_r = [r for r in p2 if re.search(r"(house|taxi|hdb)_fet_nd", r.get("log", ""))]

    p2_abl_extra = [r for r in p2_g if "nd03" in r.get("log", "") or "nd005" in r.get("log", "") or "nd05_p10" in r.get("log", "")]
    text = replace_block(text, "LIVE_STATUS", "\n".join([
        status_line(p2_g, 6, "Phase 2 gisette（-Minimal 已完成）"),
        status_line(p2_abl_extra, 3, "Phase 2a 補 nd=0.3（-Supplement）"),
        status_line(p2_m, 2, "Phase 2b MNIST（-Supplement seed0）"),
        status_line(p2_r, 6, "Phase 2c Real（-Supplement seed0）"),
        f"- **Pipeline runner**：`FeT/out/project_pipeline_runner.log`",
        f"- **Pipeline summary**：`FeT/out/project_pipeline_summary.txt`",
    ]))
    text = replace_block(text, "STEP0_B_TABLE", table_step0_b(b))
    text = replace_block(text, "STEP0_C_TABLE", table_step0_c(c))
    text = replace_block(text, "PHASE1_TABLE", table_phase1(p1))
    text = replace_block(text, "PHASE2_TABLE", table_phase2(p2))
    text = replace_block(text, "ABLATION_TABLE", table_ablation(p2))
    text = replace_block(text, "MULTI_DATASET_TABLE", table_multi_dataset(p2))

    nd03_done = len([r for r in p2_g if r.get("done") and "nd03" in r.get("log", "")]) >= 3
    mnist_done = len([r for r in p2_m if r.get("done")]) >= 2
    real_done = len([r for r in p2_r if r.get("done")]) >= 6
    if nd03_done and mnist_done and real_done:
        gate = "✅ -Supplement 完成，可撰寫最終結論（§7.5–7.6）"
    elif nd03_done:
        gate = "⏳ nd=0.3 完成；MNIST/real 待跑（-Supplement 剩餘 8 jobs）"
    else:
        gate = "⏳ -Supplement 進行中（11 jobs，見 §5.2）"
    text = replace_block(text, "STEP0_GATE", gate)

    with open(MD, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"Updated {MD}")


if __name__ == "__main__":
    main()
