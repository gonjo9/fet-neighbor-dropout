"""
Extract overfitting evidence and statistical tests from Phase 2 gisette logs.

Outputs:
  out/analysis/overfitting_curves.png
  out/analysis/generalization_gap.png
  out/analysis/phase2_evidence.json
  out/analysis/phase2_evidence_summary.txt
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "analysis"

EPOCH_RE = re.compile(
    r"Epoch: (\d+), Train Loss: [\d.eE+-]+, Train Score: ([\d.eE+-]+)"
)
VAL_RE = re.compile(
    r"Epoch: (\d+), Val Loss: [\d.eE+-]+, Val Score: ([\d.eE+-]+)"
)
BEST_RE = re.compile(
    r"Best epoch: (\d+), Train Score: ([\d.eE+-]+), Val Score: ([\d.eE+-]+), Test Score: ([\d.eE+-]+)"
)

# nd=0 uses Step 0 baseline logs (seeds 0-2); nd=0.1 uses phase2 logs
GISSETTE_PAIRS = [
    ("0", ROOT / "out/baseline_step0/gisette_fet_p10_s0_gpu0.log",
     ROOT / "out/phase2/gisette_fet_nd01_p10_s0_gpu0.log"),
    ("1", ROOT / "out/baseline_step0/gisette_fet_p10_s1_gpu0.log",
     ROOT / "out/phase2/gisette_fet_nd01_p10_s1_gpu0.log"),
    ("2", ROOT / "out/baseline_step0/gisette_fet_p10_s2_gpu0.log",
     ROOT / "out/phase2/gisette_fet_nd01_p10_s2_gpu0.log"),
]


def parse_epochs(text: str) -> dict[int, dict[str, float]]:
    train: dict[int, float] = {}
    val: dict[int, float] = {}
    for line in text.splitlines():
        m = EPOCH_RE.search(line)
        if m:
            train[int(m.group(1))] = float(m.group(2))
            continue
        m = VAL_RE.search(line)
        if m:
            val[int(m.group(1))] = float(m.group(2))
    epochs = sorted(set(train) & set(val))
    return {
        e: {"train": train[e], "val": val[e], "gap": train[e] - val[e]}
        for e in epochs
    }


def parse_best(text: str) -> dict | None:
    matches = BEST_RE.findall(text)
    if not matches:
        return None
    ep, tr, va, te = matches[-1]
    return {
        "best_epoch": int(ep),
        "train": float(tr),
        "val": float(va),
        "test": float(te),
        "gap": float(tr) - float(va),
    }


def mean_std(xs: list[float]) -> tuple[float, float]:
    n = len(xs)
    mu = sum(xs) / n
    if n < 2:
        return mu, 0.0
    var = sum((x - mu) ** 2 for x in xs) / (n - 1)
    return mu, math.sqrt(var)


def paired_ttest(diffs: list[float]) -> dict:
    """Paired one-sample t-test on differences (nd0.1 - nd0)."""
    n = len(diffs)
    if n < 2:
        return {"n": n, "mean_diff": diffs[0] if diffs else None, "p_value": None, "t_stat": None}
    mu, sd = mean_std(diffs)
    if sd == 0:
        return {"n": n, "mean_diff": mu, "std_diff": 0.0, "t_stat": float("inf"), "p_value": 0.0 if mu != 0 else 1.0}
    t = mu / (sd / math.sqrt(n))
    # two-sided p via survival approx (fine for n=3 reporting)
    try:
        from scipy import stats  # type: ignore
        p = float(stats.ttest_1samp(diffs, 0.0, alternative="two-sided").pvalue)
    except Exception:
        # Cauchy approximation fallback
        p = None
    return {"n": n, "mean_diff": mu, "std_diff": sd, "t_stat": t, "p_value": p}


def wilcoxon_signed_rank(diffs: list[float]) -> dict:
    try:
        from scipy import stats  # type: ignore
        if len(diffs) < 2:
            return {"p_value": None}
        res = stats.wilcoxon(diffs, alternative="two-sided", zero_method="wilcox")
        return {"statistic": float(res.statistic), "p_value": float(res.pvalue)}
    except Exception as e:
        return {"error": str(e), "p_value": None}


def load_log(path: Path) -> str:
    raw = path.read_bytes()
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    return raw.decode("utf-8", errors="replace")


def curve_at(epochs: dict, e: int) -> dict | None:
    if e not in epochs:
        return None
    row = epochs[e]
    return {"epoch": e, **row}


def plot_curves(series: dict, out_path: Path) -> bool:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    for label, epochs in series.items():
        es = sorted(epochs.keys())
        ax.plot(es, [epochs[e]["train"] * 100 for e in es], label=f"{label} train", linewidth=1.5)
        ax.plot(es, [epochs[e]["val"] * 100 for e in es], label=f"{label} val", linestyle="--", linewidth=1.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Gisette p=10: Train vs Validation Curves")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    for label, epochs in series.items():
        es = sorted(epochs.keys())
        ax.plot(es, [(epochs[e]["train"] - epochs[e]["val"]) * 100 for e in es], label=label, linewidth=1.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Train − Val gap (pp)")
    ax.set_title("Generalization Gap (lower = less overfitting)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)

    per_seed = []
    all_curves_nd0: dict[str, dict] = {}
    all_curves_nd01: dict[str, dict] = {}

    for seed, p0, p1 in GISSETTE_PAIRS:
        if not p0.is_file() or not p1.is_file():
            print(f"SKIP seed {seed}: missing log", file=sys.stderr)
            continue
        t0 = load_log(p0)
        t1 = load_log(p1)
        e0 = parse_epochs(t0)
        e1 = parse_epochs(t1)
        b0 = parse_best(t0)
        b1 = parse_best(t1)
        all_curves_nd0[f"nd=0 s{seed}"] = e0
        all_curves_nd01[f"nd=0.1 s{seed}"] = e1

        checkpoints = [10, 20, 50, 99]
        ck0 = {f"epoch_{c}": curve_at(e0, c) for c in checkpoints}
        ck1 = {f"epoch_{c}": curve_at(e1, c) for c in checkpoints}

        def peak_val(epochs: dict) -> dict | None:
            if not epochs:
                return None
            ep = max(epochs, key=lambda e: epochs[e]["val"])
            return {"epoch": ep, "val_pp": epochs[ep]["val"] * 100,
                    "train_pp": epochs[ep]["train"] * 100}

        per_seed.append({
            "seed": int(seed),
            "nd0_log": str(p0.relative_to(ROOT)).replace("\\", "/"),
            "nd01_log": str(p1.relative_to(ROOT)).replace("\\", "/"),
            "nd0_best": b0,
            "nd01_best": b1,
            "test_diff_pp": (b1["test"] - b0["test"]) * 100 if b0 and b1 else None,
            "gap_at_best_pp": {
                "nd0": b0["gap"] * 100 if b0 else None,
                "nd01": b1["gap"] * 100 if b1 else None,
            },
            "peak_val": {"nd0": peak_val(e0), "nd01": peak_val(e1)},
            "best_epoch": {
                "nd0": b0["best_epoch"] if b0 else None,
                "nd01": b1["best_epoch"] if b1 else None,
            },
            "checkpoints": {"nd0": ck0, "nd01": ck1},
        })

    test_diffs = [r["test_diff_pp"] for r in per_seed if r["test_diff_pp"] is not None]
    gap0 = [r["gap_at_best_pp"]["nd0"] for r in per_seed if r["gap_at_best_pp"]["nd0"] is not None]
    gap1 = [r["gap_at_best_pp"]["nd01"] for r in per_seed if r["gap_at_best_pp"]["nd01"] is not None]
    gap_diffs = [g1 - g0 for g0, g1 in zip(gap0, gap1)]

    # Mean gap at epoch 50 across seeds
    gap50_nd0, gap50_nd01 = [], []
    for r in per_seed:
        c0 = r["checkpoints"]["nd0"].get("epoch_50")
        c1 = r["checkpoints"]["nd01"].get("epoch_50")
        if c0:
            gap50_nd0.append(c0["gap"] * 100)
        if c1:
            gap50_nd01.append(c1["gap"] * 100)

    ttest_test = paired_ttest(test_diffs)
    ttest_gap_best = paired_ttest(gap_diffs)
    wilcoxon_test = wilcoxon_signed_rank(test_diffs)

    # Aggregate mean curves (nd=0 vs nd=0.1) for plotting
    def mean_curve(curves: dict[str, dict]) -> dict[int, dict]:
        by_e: dict[int, list[dict]] = {}
        for epochs in curves.values():
            for e, row in epochs.items():
                by_e.setdefault(e, []).append(row)
        out = {}
        for e, rows in sorted(by_e.items()):
            out[e] = {
                "train": sum(r["train"] for r in rows) / len(rows),
                "val": sum(r["val"] for r in rows) / len(rows),
            }
            out[e]["gap"] = out[e]["train"] - out[e]["val"]
        return out

    mean_nd0 = mean_curve({k: v for k, v in all_curves_nd0.items()})
    mean_nd01 = mean_curve({k: v for k, v in all_curves_nd01.items()})

    plotted = plot_curves({"nd=0 (mean)": mean_nd0, "nd=0.1 (mean)": mean_nd01},
                          OUT / "overfitting_curves.png")

    best_epochs_nd0 = [r["best_epoch"]["nd0"] for r in per_seed if r["best_epoch"]["nd0"] is not None]
    best_epochs_nd01 = [r["best_epoch"]["nd01"] for r in per_seed if r["best_epoch"]["nd01"] is not None]
    peak_val_nd0 = [r["peak_val"]["nd0"]["val_pp"] for r in per_seed if r["peak_val"]["nd0"]]
    peak_val_nd01 = [r["peak_val"]["nd01"]["val_pp"] for r in per_seed if r["peak_val"]["nd01"]]
    peak_val_diffs = [a - b for a, b in zip(peak_val_nd01, peak_val_nd0)]

    summary = {
        "description": "Overfitting and statistical evidence for gisette nd=0 vs nd=0.1 (seeds 0-2)",
        "per_seed": per_seed,
        "best_validation_epoch": {
            "nd0_mean": mean_std([float(x) for x in best_epochs_nd0])[0],
            "nd01_mean": mean_std([float(x) for x in best_epochs_nd01])[0],
            "interpretation": "Earlier best epoch with ND may indicate less prolonged overfitting before peak.",
        },
        "peak_validation_accuracy_pp": {
            "nd0_mean": mean_std(peak_val_nd0)[0],
            "nd01_mean": mean_std(peak_val_nd01)[0],
            "paired_diffs_pp": peak_val_diffs,
            "paired_ttest": paired_ttest(peak_val_diffs),
        },
        "test_accuracy_pp": {
            "nd0_mean": mean_std([r["nd0_best"]["test"] * 100 for r in per_seed if r["nd0_best"]])[0],
            "nd01_mean": mean_std([r["nd01_best"]["test"] * 100 for r in per_seed if r["nd01_best"]])[0],
            "paired_diffs_pp": test_diffs,
            "paired_ttest": ttest_test,
            "wilcoxon": wilcoxon_test,
            "significant_at_005": bool(ttest_test.get("p_value") is not None and ttest_test["p_value"] < 0.05),
        },
        "generalization_gap_at_best_val_pp": {
            "nd0_mean": mean_std(gap0)[0],
            "nd01_mean": mean_std(gap1)[0],
            "paired_gap_diffs_pp": gap_diffs,
            "paired_ttest": ttest_gap_best,
            "interpretation": "Negative gap diff means nd=0.1 has smaller train-val gap (less overfitting).",
        },
        "generalization_gap_at_epoch_50_pp": {
            "nd0_mean": mean_std(gap50_nd0)[0] if gap50_nd0 else None,
            "nd01_mean": mean_std(gap50_nd01)[0] if gap50_nd01 else None,
        },
        "mean_curves_epoch50": {
            "nd0": curve_at(mean_nd0, 50),
            "nd01": curve_at(mean_nd01, 50),
        },
        "plots": {
            "overfitting_curves": str((OUT / "overfitting_curves.png").relative_to(ROOT)).replace("\\", "/")
            if plotted else None,
        },
    }

    json_path = OUT / "phase2_evidence.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "=== Phase 2 Overfitting & Statistical Evidence (gisette) ===",
        f"Test acc mean: nd=0 {summary['test_accuracy_pp']['nd0_mean']:.2f}% | nd=0.1 {summary['test_accuracy_pp']['nd01_mean']:.2f}%",
        f"Paired test diff (pp): {test_diffs} | mean {ttest_test.get('mean_diff', 0):.3f}",
        f"Paired t-test p-value: {ttest_test.get('p_value')}",
        f"Significant at 0.05: {summary['test_accuracy_pp']['significant_at_005']}",
        f"Gap at best val (pp): nd=0 {summary['generalization_gap_at_best_val_pp']['nd0_mean']:.2f} | nd=0.1 {summary['generalization_gap_at_best_val_pp']['nd01_mean']:.2f}",
        f"Gap at epoch 50 (pp): nd=0 {summary['generalization_gap_at_epoch_50_pp']['nd0_mean']:.2f} | nd=0.1 {summary['generalization_gap_at_epoch_50_pp']['nd01_mean']:.2f}",
        f"Mean best epoch: nd=0 {summary['best_validation_epoch']['nd0_mean']:.1f} | nd=0.1 {summary['best_validation_epoch']['nd01_mean']:.1f}",
        f"Peak val acc (pp): nd=0 {summary['peak_validation_accuracy_pp']['nd0_mean']:.2f} | nd=0.1 {summary['peak_validation_accuracy_pp']['nd01_mean']:.2f}",
    ]
    txt_path = OUT / "phase2_evidence_summary.txt"
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
