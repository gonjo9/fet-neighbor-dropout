"""
Build the full paper reproduction job list (FeT repo + run_scale / ablation *.sh).
Jobs are run sequentially via run_full_reproduction.ps1.
"""
from __future__ import annotations

import json
import os

ROOT = os.path.join(os.path.dirname(__file__), "..")

# (log_path_relative, script, args_list)
Job = tuple[str, str, list[str]]

FET_SCALE_BASE = [
    "--knn-k", "100", "-nh", "1", "-ded", "200", "-ked", "200",
    "-nlb", "1", "-nab", "1", "--dropout", "0.0", "--party-dropout", "0.6", "-paf", "1", "-w", "100",
]

# RTX 3090 24GB: restore paper default bs=128 for p=10; 4060 8GB used 64
FET_SCALE_BS = {10: 128, 20: 64, 30: 48, 40: 32, 50: 32}


def fet_scale_args(party: int) -> list[str]:
    return FET_SCALE_BASE + ["-bs", str(FET_SCALE_BS.get(party, 16))]
NOISE = "0.05"
GPU = "0"

# --fast：8GB 單卡加速（仍滿足 Step 0 驗收；見專題進度統整.md）
# --minimal：僅 Phase 2 演算法對照（Step 0 A 為 baseline；跳過 B/C/Phase 1）
FAST = False
MINIMAL = False
SUPPLEMENT = False
FAST_SEEDS = (0, 1, 2)
MINIMAL_SEEDS = (0, 1, 2)
SUPPLEMENT_SEEDS = (0,)  # 跨資料集只驗 1 seed，省時
MINIMAL_ND_RATES = ("0.1", "0.2")
ABLATION_ND_SUPPLEMENT = ("0.05", "0.3", "0.5")  # -Complete 用
ABLATION_ND_LEAN = ("0.3",)  # -Supplement：已有 0/0.1/0.2，補高 end 證明倒 U
BEST_ND = "0.1"  # 暫定最佳；完整 ablation 後可更新


def _p2_seeds() -> tuple[int, ...]:
    if SUPPLEMENT:
        return SUPPLEMENT_SEEDS
    return MINIMAL_SEEDS


def _ablation_nd_rates() -> tuple[str, ...]:
    if SUPPLEMENT:
        return ABLATION_ND_LEAN
    return ABLATION_ND_SUPPLEMENT
MNIST_FET_EPOCHS_FAST = "50"  # 論文 ablation mnist 用 30；s0 best epoch=35

REAL_SPECS = [
    ("house", "rmse", "1", "100", "4", "100", "100", "3", "3", "1", "0.3"),
    ("taxi", "rmse", "1", "50", "4", "100", "100", "3", "3", "1", "0.3", "3e-4"),
    ("hdb", "rmse", "1", "100", "4", "100", "100", "1", "2", "1", "0.3"),
]


def nd_tag(nd: str) -> str:
    """0.1→nd01, 0.05→nd005, 0.5→nd05（log 檔名用）"""
    return nd.replace(".", "")


def scale_jobs() -> list[Job]:
    jobs: list[Job] = []
    for dataset, n_class in [("gisette", "2"), ("mnist", "10")]:
        for seed in range(5):
            for party in (10, 20, 30, 40, 50):
                for mode, script in [("fet", "src/script/train_fet.py"), ("solo", "src/script/train_solo.py")]:
                    log = f"out/scale/{dataset}/{mode}_{dataset}_p{party}_s{seed}.log"
                    args = [
                        "-d", dataset, "-m", "acc", "-c", n_class, "-p", str(party),
                        "-s", str(seed), "--key-noise", NOISE, "-g", GPU,
                    ]
                    if mode == "fet":
                        args.extend(fet_scale_args(party))
                    else:
                        args.extend(["-w", "100"])
                    jobs.append((log, script, args))
    return jobs


def real_jobs() -> list[Job]:
    jobs: list[Job] = []
    specs = [
        ("house", "rmse", "1", "100", "4", "100", "100", "3", "3", "1", "0.3"),
        ("taxi", "rmse", "1", "50", "4", "100", "100", "3", "3", "1", "0.3", "3e-4"),
        ("hdb", "rmse", "1", "100", "4", "100", "100", "1", "2", "1", "0.3"),
    ]
    for seed in range(5):
        for row in specs:
            d = row[0]
            args = [
                "-d", d, "-m", row[1], "-c", row[2], "-p", "2", "-s", str(seed),
                "--knn-k", "100", "-nh", row[4], "-ded", row[5], "-ked", row[6],
                "-nlb", row[7], "-nab", row[8], "-paf", row[9], "--dropout", row[10], "-g", GPU,
            ]
            if d == "taxi":
                args.extend(["-e", row[3], "-lr", row[11]])
            log = f"out/real/{d}_seed{seed}.log"
            jobs.append((log, "src/script/train_fet.py", args))
    return jobs


def ablation_dm() -> list[Job]:
    jobs = []
    for dataset, n_class, epochs in [("gisette", "2", "50"), ("mnist", "10", "30")]:
        base = [
            "-d", dataset, "-m", "acc", "-c", n_class, "-p", "50", "--key-noise", NOISE,
            "-g", GPU, "-e", epochs, "--knn-k", "100", "-w", "100", "-nh", "1",
            "-ded", "200", "-ked", "200", "-nlb", "1", "-nab", "1", "--dropout", "0.0",
            "-paf", "1", "--party-dropout", "0.6",
        ]
        for seed in range(5):
            jobs.append((f"out/ablation-dm-or-not/{dataset}/fet_p50_s{seed}_dm.log", "src/script/train_fet.py", base + ["-s", str(seed)]))
            jobs.append((f"out/ablation-dm-or-not/{dataset}/fet_p50_s{seed}_no_dm.log", "src/script/train_fet.py", base + ["-s", str(seed), "--disable-dm"]))
    return jobs


def ablation_pe() -> list[Job]:
    jobs = []
    pdo = "0.6"
    for dataset, n_class, epochs in [("gisette", "2", "50"), ("mnist", "10", "30")]:
        base = [
            "-d", dataset, "-m", "acc", "-c", n_class, "-p", "50", "--key-noise", NOISE,
            "-g", GPU, "-e", epochs, "--knn-k", "100", "-w", "100", "-nh", "1",
            "-ded", "200", "-ked", "200", "-nlb", "1", "-nab", "1", "--dropout", "0.0",
            "-paf", "1", f"--party-dropout", pdo,
        ]
        for seed in range(5):
            jobs.append((f"out/ablation-pe-or-not/{dataset}/fet_p50_s{seed}.log", "src/script/train_fet.py", base + ["-s", str(seed)]))
            jobs.append((f"out/ablation-pe-or-not/{dataset}/fet_p50_s{seed}_no_pe.log", "src/script/train_fet.py", base + ["-s", str(seed), "--disable-pe"]))
    return jobs


def ablation_party_dropout() -> list[Job]:
    jobs = []
    for dataset, n_class, epochs in [("gisette", "2", "50"), ("mnist", "10", "30")]:
        for seed in range(5):
            for pdo in ("0", "0.2", "0.4", "0.6", "0.8", "1.0"):
                args = [
                    "-d", dataset, "-m", "acc", "-c", n_class, "-p", "50", "--key-noise", NOISE,
                    "-s", str(seed), "-g", GPU, "-e", epochs, "--knn-k", "100", "-w", "100",
                    "-nh", "1", "-ded", "200", "-ked", "200", "-nlb", "1", "-nab", "1",
                    "--dropout", "0.0", "-paf", "2", f"--party-dropout", pdo,
                ]
                log = f"out/ablation-party-dropout/{dataset}/fet_p50_pdo{pdo}_s{seed}.log"
                jobs.append((log, "src/script/train_fet.py", args))
    return jobs


def ablation_keynoise() -> list[Job]:
    jobs = []
    for dataset, n_class, epochs, nh, nlb, nab in [
        ("gisette", "2", "50", "1", "1", "1"),
        ("mnist", "10", "30", "4", "6", "6"),
    ]:
        for seed in range(5):
            for noise in ("0.02", "0.05", "0.06", "0.07", "0.1"):
                args = [
                    "-d", dataset, "-m", "acc", "-c", n_class, "-p", "50", "--key-noise", noise,
                    "-s", str(seed), "-g", GPU, "-e", epochs, "--knn-k", "100", "-w", "100",
                    "-nh", nh, "-ded", "200", "-ked", "200", "-nlb", nlb, "-nab", nab,
                    "--dropout", "0.0", "-paf", "1", "--party-dropout", "0.6",
                ]
                log = f"out/ablation-keynoise/{dataset}/fet_p50_noise{noise}_s{seed}.log"
                jobs.append((log, "src/script/train_fet.py", args))
    return jobs


def ablation_knnk_syn() -> list[Job]:
    jobs = []
    party = "20"
    for dataset, n_class, epochs in [("gisette", "2", "50"), ("mnist", "10", "50")]:
        for seed in range(5):
            for knn in ("1", "5", "10", "20", "40", "60", "80", "100"):
                args = [
                    "-d", dataset, "-m", "acc", "-c", n_class, "-p", party, "--key-noise", NOISE,
                    "-s", str(seed), "-g", GPU, "-e", epochs, f"--knn-k", knn, "-w", "100",
                    "-nh", "1", "-ded", "200", "-ked", "200", "-nlb", "1", "-nab", "1",
                    "--dropout", "0.0", "-paf", "1", "--party-dropout", "0.6",
                ]
                log = f"out/ablation-knnk/{dataset}/fet_p{party}_k{knn}_s{seed}.log"
                jobs.append((log, "src/script/train_fet.py", args))
    return jobs


def ablation_knnk_real() -> list[Job]:
    jobs = []
    specs = [
        ("house", "rmse", "1", "100", "4", "100", "100", "3", "3", "1", "0.3"),
        ("taxi", "rmse", "1", "100", "4", "100", "100", "3", "3", "1", "0.3"),
        ("hdb", "rmse", "1", "100", "4", "100", "100", "1", "2", "1", "0.1"),
    ]
    for dataset, *rest in specs:
        for seed in range(5):
            for knn in ("1", "5", "10", "20", "40", "60", "80", "100"):
                args = [
                    "-d", dataset, "-m", rest[0], "-c", rest[1], "-p", "2", "-s", str(seed),
                    "-g", GPU, "-e", rest[2], "--knn-k", knn, "-nh", rest[3],
                    "-ded", rest[4], "-ked", rest[5], "-nlb", rest[6], "-nab", rest[7],
                    "-paf", rest[8], "--dropout", rest[9],
                ]
                log = f"out/ablation-knnk-real/{dataset}/fet_k{knn}_s{seed}.log"
                jobs.append((log, "src/script/train_fet.py", args))
    return jobs


def ablation_pe_avg_freq() -> list[Job]:
    jobs = []
    for dataset, n_class, epochs in [("gisette", "2", "50"), ("mnist", "10", "30")]:
        for np_ in ("2", "5", "20", "50"):
            for seed in range(5):
                for paf in ("0", "1", "2", "3", "5", "10"):
                    args = [
                        "-d", dataset, "-m", "acc", "-c", n_class, "-p", np_, "--key-noise", NOISE,
                        "-s", str(seed), "-g", GPU, "-e", epochs, "--knn-k", "100", "-w", "100",
                        "-nh", "1", "-ded", "200", "-ked", "200", "-nlb", "1", "-nab", "1",
                        "--dropout", "0.0", "-paf", paf,
                    ]
                    log = f"out/ablation-pe-avg-freq/{dataset}/fet_p{np_}_paf{paf}_s{seed}.log"
                    jobs.append((log, "src/script/train_fet.py", args))
    return jobs


def privacy_jobs() -> list[Job]:
    """Figure 8 style: dp-sample on gisette/mnist p=50, noise=0.05."""
    jobs = []
    for dataset, n_class, epochs in [("gisette", "2", "50"), ("mnist", "10", "30")]:
        for seed in range(5):
            for sample in ("0.2", "0.5", "1.0"):
                args = [
                    "-d", dataset, "-m", "acc", "-c", n_class, "-p", "50", "--key-noise", NOISE,
                    "-s", str(seed), "-g", GPU, "-e", epochs, "--knn-k", "100", "-w", "100",
                    "-nh", "1", "-ded", "200", "-ked", "200", "-nlb", "1", "-nab", "1",
                    "--dropout", "0.0", "-paf", "1", "--party-dropout", "0.6",
                    "--dp-sample", sample,
                ]
                log = f"out/privacy-dp-sample/{dataset}/fet_p50_sample{sample}_s{seed}.log"
                jobs.append((log, "src/script/train_fet.py", args))
    return jobs


def step0_b_jobs() -> list[Job]:
    """Step 0 item B: MNIST p=10, FeT + Solo."""
    jobs: list[Job] = []
    seeds = FAST_SEEDS if FAST else range(5)
    for seed in seeds:
        for mode, script in [("fet", "src/script/train_fet.py"), ("solo", "src/script/train_solo.py")]:
            log = f"out/step0_b/mnist_{mode}_p10_s{seed}_gpu0.log"
            args = [
                "-d", "mnist", "-m", "acc", "-c", "10", "-p", "10",
                "-s", str(seed), "--key-noise", NOISE, "-g", GPU,
            ]
            if mode == "fet":
                args.extend(fet_scale_args(10))
                if FAST:
                    args.extend(["-e", MNIST_FET_EPOCHS_FAST])
            else:
                args.extend(["-w", "100"])
            jobs.append((log, script, args))
    return jobs


def step0_c_jobs() -> list[Job]:
    """Step 0 item C: house / taxi / hdb, FeT only."""
    jobs: list[Job] = []
    specs = [
        ("house", "rmse", "1", "100", "4", "100", "100", "3", "3", "1", "0.3"),
        ("taxi", "rmse", "1", "50", "4", "100", "100", "3", "3", "1", "0.3", "3e-4"),
        ("hdb", "rmse", "1", "100", "4", "100", "100", "1", "2", "1", "0.3"),
    ]
    seeds = FAST_SEEDS if FAST else range(5)
    for seed in seeds:
        for row in specs:
            d = row[0]
            args = [
                "-d", d, "-m", row[1], "-c", row[2], "-p", "2", "-s", str(seed),
                "--knn-k", "100", "-nh", row[4], "-ded", row[5], "-ked", row[6],
                "-nlb", row[7], "-nab", row[8], "-paf", row[9], "--dropout", row[10], "-g", GPU,
            ]
            if d == "taxi":
                args.extend(["-e", row[3], "-lr", row[11]])
            log = f"out/step0_c/{d}_fet_s{seed}_gpu0.log"
            jobs.append((log, "src/script/train_fet.py", args))
    return jobs


def phase1_jobs() -> list[Job]:
    """Phase 1: optimized FeT on gisette p=10."""
    jobs: list[Job] = []
    seeds = FAST_SEEDS if FAST else range(5)
    for seed in seeds:
        log = f"out/phase1/gisette_fet_p10_s{seed}_gpu0.log"
        args = [
            "-d", "gisette", "-m", "acc", "-c", "2", "-p", "10",
            "-s", str(seed), "--key-noise", NOISE, "-g", GPU,
            "--num-workers", "4", "--use-amp", "--use-compile",
        ]
        args.extend(fet_scale_args(10))
        jobs.append((log, "src/script/train_fet.py", args))
    return jobs


def _phase2_job(nd: str, seed: int, *, with_engineering: bool) -> Job:
    log = f"out/phase2/gisette_fet_nd{nd_tag(nd)}_p10_s{seed}_gpu0.log"
    args = [
        "-d", "gisette", "-m", "acc", "-c", "2", "-p", "10",
        "-s", str(seed), "--key-noise", NOISE, "-g", GPU,
        "--neighbor-dropout", nd,
    ]
    if with_engineering:
        args.extend(["--num-workers", "4", "--use-amp", "--use-compile"])
    args.extend(fet_scale_args(10))
    return (log, "src/script/train_fet.py", args)


def phase2_jobs() -> list[Job]:
    """Phase 2: Neighbor Dropout on gisette p=10."""
    jobs: list[Job] = []
    nd_rates = MINIMAL_ND_RATES if MINIMAL else (("0.2",) if FAST else ("0.1", "0.2", "0.3"))
    p2_seeds = MINIMAL_SEEDS if MINIMAL else ((0, 1) if FAST else range(3))
    eng = not MINIMAL
    for nd in nd_rates:
        for seed in p2_seeds:
            jobs.append(_phase2_job(nd, seed, with_engineering=eng))
    return jobs


def phase2_ablation_jobs() -> list[Job]:
    """補齊 gisette ablation（-Supplement 僅 nd=0.3×3 seeds；0/0.1/0.2 已有）。"""
    jobs: list[Job] = []
    for nd in _ablation_nd_rates():
        for seed in MINIMAL_SEEDS:  # ablation 固定 3 seeds，才有 mean±std
            jobs.append(_phase2_job(nd, seed, with_engineering=False))
    return jobs


def phase2_mnist_jobs() -> list[Job]:
    """MNIST 跨資料集：nd=0 baseline + nd=best。"""
    jobs: list[Job] = []
    for nd in ("0", BEST_ND):
        for seed in _p2_seeds():
            log = f"out/phase2/mnist_fet_nd{nd_tag(nd)}_p10_s{seed}_gpu0.log"
            args = [
                "-d", "mnist", "-m", "acc", "-c", "10", "-p", "10",
                "-s", str(seed), "--key-noise", NOISE, "-g", GPU,
                "--neighbor-dropout", nd,
            ]
            args.extend(fet_scale_args(10))
            args.extend(["-e", MNIST_FET_EPOCHS_FAST])
            jobs.append((log, "src/script/train_fet.py", args))
    return jobs


def phase2_real_jobs() -> list[Job]:
    """Real 跨資料集：house/taxi/hdb，nd=0 + nd=best。"""
    jobs: list[Job] = []
    for nd in ("0", BEST_ND):
        for seed in _p2_seeds():
            for row in REAL_SPECS:
                d = row[0]
                args = [
                    "-d", d, "-m", row[1], "-c", row[2], "-p", "2", "-s", str(seed),
                    "--knn-k", "100", "-nh", row[4], "-ded", row[5], "-ked", row[6],
                    "-nlb", row[7], "-nab", row[8], "-paf", row[9], "--dropout", row[10],
                    "-g", GPU, "--neighbor-dropout", nd,
                ]
                if d == "taxi":
                    args.extend(["-e", row[3], "-lr", row[11]])
                log = f"out/phase2/{d}_fet_nd{nd_tag(nd)}_s{seed}_gpu0.log"
                jobs.append((log, "src/script/train_fet.py", args))
    return jobs


def phase2_complete_jobs() -> list[Job]:
    return phase2_ablation_jobs() + phase2_mnist_jobs() + phase2_real_jobs()


def phase2_supplement_jobs() -> list[Job]:
    """精簡補跑：11 jobs（見專題進度統整.md -Supplement）。"""
    global SUPPLEMENT
    prev = SUPPLEMENT
    SUPPLEMENT = True
    try:
        return phase2_ablation_jobs() + phase2_mnist_jobs() + phase2_real_jobs()
    finally:
        SUPPLEMENT = prev


PHASES = {
    "step0_b": step0_b_jobs,
    "step0_c": step0_c_jobs,
    "phase1": phase1_jobs,
    "phase2": phase2_jobs,
    "phase2_ablation": phase2_ablation_jobs,
    "phase2_mnist": phase2_mnist_jobs,
    "phase2_real": phase2_real_jobs,
    "phase2_complete": phase2_complete_jobs,
    "phase2_supplement": phase2_supplement_jobs,
    "scale": scale_jobs,
    "real": real_jobs,
    "ablation_dm": ablation_dm,
    "ablation_pe": ablation_pe,
    "ablation_party_dropout": ablation_party_dropout,
    "ablation_keynoise": ablation_keynoise,
    "ablation_knnk": ablation_knnk_syn,
    "ablation_knnk_real": ablation_knnk_real,
    "ablation_pe_avg_freq": ablation_pe_avg_freq,
    "privacy": privacy_jobs,
}


def main():
    import argparse
    global FAST, MINIMAL, SUPPLEMENT
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=list(PHASES.keys()) + ["all", "minimal", "complete", "supplement"], default="all")
    p.add_argument("-o", "--output", default="scripts/experiment_queue.json")
    p.add_argument("--fast", action="store_true",
                   help="3 seeds, MNIST FeT 50 epochs, Phase2 nd=0.2 x2 seeds")
    p.add_argument("--minimal", action="store_true",
                   help="Phase 2 only: nd=0.1/0.2 x seeds 0-2, no Phase 1 flags (baseline=Step 0 A)")
    p.add_argument("--supplement", action="store_true",
                   help="Lean 9 jobs: ablation nd=0.3 x3 + MNIST/real seed0 only")
    args = p.parse_args()
    FAST = args.fast
    MINIMAL = args.minimal or args.phase == "minimal"
    SUPPLEMENT = args.supplement or args.phase in ("supplement", "phase2_supplement")

    jobs: list[Job] = []
    if MINIMAL:
        jobs.extend(phase2_jobs())
    elif SUPPLEMENT or args.phase in ("supplement", "phase2_supplement"):
        jobs.extend(phase2_supplement_jobs())
    elif args.phase == "complete":
        jobs.extend(phase2_complete_jobs())
    elif args.phase == "all":
        for name in ("step0_b", "step0_c", "phase1", "phase2"):
            jobs.extend(PHASES[name]())
    else:
        jobs.extend(PHASES[args.phase]())

    out = [{"log": j[0], "script": j[1], "args": j[2]} for j in jobs]
    out_path = os.path.join(ROOT, args.output)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {len(out)} jobs to {out_path}")


if __name__ == "__main__":
    main()
