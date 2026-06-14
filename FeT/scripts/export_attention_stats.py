"""
Train (or load) gisette FeT checkpoints for nd=0 vs nd=0.1, then export
secondary-party self-attention statistics and heatmaps in eval mode.

Outputs under out/analysis/attention/:
  attention_stats.json
  heatmap_nd0_party1.png
  heatmap_nd01_party1.png
  entropy_comparison.png
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch_optimizer as optim
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.win_compat import patch_os_uname  # noqa: E402

patch_os_uname()

from src.dataset.VFLDataset import VFLSynAlignedDataset  # noqa: E402
from src.dataset.VFLRealDataset import VFLRealDataset  # noqa: E402
from src.model.FeT import FeT  # noqa: E402
from src.train.Fit import fit, preprocess_Xs_y  # noqa: E402
from src.utils.BasicUtils import get_metric_from_str, get_metric_positive_from_str  # noqa: E402

OUT_DIR = ROOT / "out" / "analysis" / "attention"
CKPT_DIR = ROOT / "out" / "analysis" / "checkpoints"

GISSETTE_FET_ARGS = dict(
    data_embed_dim=200,
    key_embed_dim=200,
    num_heads=1,
    dropout=0.0,
    party_dropout=0.6,
    n_local_blocks=1,
    n_agg_blocks=1,
    knn_k=100,
    n_classes=2,
    batch_size=64,
    epochs=100,
    lr=1e-3,
    weight_decay=1e-5,
    parties=10,
    seed=0,
    key_noise=0.05,
    gpu=0,
)


def build_datasets(seed: int, parties: int, knn_k: int, key_noise: float):
    syn_dataset_dir = ROOT / "data" / "syn" / "gisette" / f"noise{key_noise}"
    syn_aligned = VFLSynAlignedDataset.from_pickle(
        str(syn_dataset_dir), "gisette", parties,
        primary_party_id=0, splitter="imp", weight=100, beta=1, seed=seed, type=None,
    )
    for local_dataset in syn_aligned.local_datasets:
        local_dataset.key = np.arange(len(local_dataset)).reshape(-1, 1)
    syn_dataset = VFLRealDataset.from_syn_aligned(syn_aligned, ks=knn_k)
    syn_dataset.key_cols = 1
    train_dataset, val_dataset, test_dataset = syn_dataset.split_train_test_primary(
        val_ratio=0.1, test_ratio=0.2, random_state=seed,
    )
    x_scalers = train_dataset.normalize_(include_key=True)
    val_dataset.normalize_(scalers=x_scalers, include_key=True)
    test_dataset.normalize_(scalers=x_scalers, include_key=True)
    train_dataset.scale_y_(0, 1)
    val_dataset.scale_y_(0, 1)
    test_dataset.scale_y_(0, 1)
    train_dataset.to_tensor_()
    val_dataset.to_tensor_()
    test_dataset.to_tensor_()
    return train_dataset, val_dataset, test_dataset


def build_model(train_dataset, neighbor_dropout: float, args: dict) -> FeT:
    return FeT(
        key_dims=train_dataset.local_key_channels,
        data_dims=train_dataset.local_input_channels,
        out_dim=1,
        data_embed_dim=args["data_embed_dim"],
        key_embed_dim=args["key_embed_dim"],
        num_heads=args["num_heads"],
        dropout=args["dropout"],
        party_dropout=args["party_dropout"],
        n_embeddings=None,
        out_activation=nn.Sigmoid(),
        n_local_blocks=args["n_local_blocks"],
        n_agg_blocks=args["n_agg_blocks"],
        k=args["knn_k"],
        enable_pe=True,
        enable_dm=True,
        neighbor_dropout=neighbor_dropout,
    )


def train_if_needed(
    neighbor_dropout: float,
    ckpt_path: Path,
    train_dataset,
    val_dataset,
    test_dataset,
    args: dict,
    force: bool,
) -> Path:
    if ckpt_path.is_file() and not force:
        print(f"SKIP train nd={neighbor_dropout}: {ckpt_path}")
        return ckpt_path

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    model = build_model(train_dataset, neighbor_dropout, args)
    optimizer = optim.Lamb(model.parameters(), lr=args["lr"], weight_decay=args["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=5, verbose=True)
    train_loader = DataLoader(train_dataset, batch_size=args["batch_size"], shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args["batch_size"], shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=args["batch_size"], shuffle=False, num_workers=0)
    metric_fn = get_metric_from_str("acc")
    metric_positive = get_metric_positive_from_str("acc")

    print(f"TRAIN nd={neighbor_dropout} -> {ckpt_path}")
    fit(
        model, optimizer, nn.BCELoss(), metric_fn, train_loader,
        test_loader=test_loader, epochs=args["epochs"], gpu_id=args["gpu"],
        n_classes=args["n_classes"], task="bin-cls", scheduler=scheduler, has_key=True,
        val_loader=val_loader, metric_positive=metric_positive, y_scaler=None,
        solo=False, writer=None, log_timestamp=None, visualize=False,
        model_path=str(ckpt_path), dataset_name="gisette", use_amp=False,
        average_pe_freq=1,
    )
    return ckpt_path


def attention_entropy(attn: torch.Tensor, eps: float = 1e-12) -> float:
    """Mean Shannon entropy over query rows ( attn: [B, H, Lq, Lk] or [B, Lq, Lk] )."""
    if attn.dim() == 4:
        attn = attn.mean(dim=1)
    attn = attn.clamp(min=eps)
    ent = -(attn * attn.log()).sum(dim=-1)
    return float(ent.mean().cpu())


def max_attention(attn: torch.Tensor) -> float:
    if attn.dim() == 4:
        attn = attn.mean(dim=1)
    return float(attn.max(dim=-1).values.mean().cpu())


def effective_neighbors(attn: torch.Tensor, eps: float = 1e-12) -> float:
    """Inverse participation ratio: 1 / sum(p^2). Higher = more spread."""
    if attn.dim() == 4:
        attn = attn.mean(dim=1)
    s2 = (attn ** 2).sum(dim=-1).clamp(min=eps)
    return float((1.0 / s2).mean().cpu())


@torch.no_grad()
def collect_attention_stats(
    model: FeT,
    loader: DataLoader,
    device: torch.device,
    max_batches: int = 5,
    party_idx: int = 1,
) -> dict:
    model.eval()
    entropies, maxes, effs = [], [], []
    sample_attn = None

    for bi, (Xs, y) in enumerate(loader):
        if bi >= max_batches:
            break
        Xs, y = preprocess_Xs_y(Xs, y, device, "bin-cls", solo=False, has_key=True)
        for p in range(model.n_parties):
            if p != model.primary_party_id:
                model.self_attns[p].attn_weights = []
        _ = model(Xs, visualize=True)
        chain = model.self_attns[party_idx]
        if not chain.attn_weights:
            continue
        attn = chain.attn_weights[-1].detach().cpu()
        entropies.append(attention_entropy(attn))
        maxes.append(max_attention(attn))
        effs.append(effective_neighbors(attn))
        if sample_attn is None:
            sample_attn = attn.mean(dim=1)[0].numpy() if attn.dim() == 4 else attn[0].numpy()

    return {
        "party_idx": party_idx,
        "n_batches": len(entropies),
        "mean_entropy": float(np.mean(entropies)) if entropies else None,
        "mean_max_weight": float(np.mean(maxes)) if maxes else None,
        "mean_effective_neighbors": float(np.mean(effs)) if effs else None,
        "sample_attn_shape": list(sample_attn.shape) if sample_attn is not None else None,
        "sample_attn": sample_attn,
    }


def save_heatmap(matrix: np.ndarray, path: Path, title: str, max_size: int = 80):
    """Crop/pool large KxK maps for visualization."""
    m = matrix
    if m.ndim == 3:
        m = m.mean(axis=0)
    if m.shape[0] > max_size:
        step = m.shape[0] // max_size
        m = m[::step, ::step]
    plt.figure(figsize=(8, 6))
    plt.imshow(m, cmap="viridis", aspect="auto")
    plt.colorbar(label="Attention weight")
    plt.title(title)
    plt.xlabel("Key position (neighbor)")
    plt.ylabel("Query position (neighbor)")
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_entropy_bar(stats: dict, out_path: Path):
    labels = ["nd=0", "nd=0.1"]
    keys = ["nd0", "nd01"]
    metrics = [
        ("mean_entropy", "Mean attention entropy\n(higher = more spread)"),
        ("mean_max_weight", "Mean max attention weight\n(lower = less peaked)"),
        ("mean_effective_neighbors", "Effective neighbors\n(higher = more spread)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (key, title) in zip(axes, metrics):
        vals = [stats[k][key] for k in keys]
        ax.bar(labels, vals, color=["#4C72B0", "#55A868"])
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Secondary-party self-attention (party 1, gisette val, eval mode)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--party-idx", type=int, default=1)
    p.add_argument("--max-batches", type=int, default=5)
    p.add_argument("--force-train", action="store_true")
    p.add_argument("--skip-train", action="store_true", help="only analyze existing checkpoints")
    p.add_argument("-g", "--gpu", type=int, default=0)
    args_cli = p.parse_args()

    cfg = {**GISSETTE_FET_ARGS, "seed": args_cli.seed, "gpu": args_cli.gpu}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, test_ds = build_datasets(cfg["seed"], cfg["parties"], cfg["knn_k"], cfg["key_noise"])
    device = torch.device("cuda" if cfg["gpu"] >= 0 and torch.cuda.is_available() else "cpu")

    ckpt0 = CKPT_DIR / f"gisette_nd0_p{cfg['parties']}_s{cfg['seed']}.pt"
    ckpt1 = CKPT_DIR / f"gisette_nd01_p{cfg['parties']}_s{cfg['seed']}.pt"

    if not args_cli.skip_train:
        train_if_needed(0.0, ckpt0, train_ds, val_ds, test_ds, cfg, args_cli.force_train)
        train_if_needed(0.1, ckpt1, train_ds, val_ds, test_ds, cfg, args_cli.force_train)
    else:
        if not ckpt0.is_file() or not ckpt1.is_file():
            raise FileNotFoundError(f"Missing checkpoints under {CKPT_DIR}")

    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=0)
    results = {}

    for tag, nd, ckpt in [("nd0", 0.0, ckpt0), ("nd01", 0.1, ckpt1)]:
        model = build_model(train_ds, nd, cfg)
        model.load(str(ckpt))
        model.to(device)
        stats = collect_attention_stats(
            model, val_loader, device, max_batches=args_cli.max_batches, party_idx=args_cli.party_idx,
        )
        hm_path = OUT_DIR / f"heatmap_{tag}_party{args_cli.party_idx}.png"
        if stats["sample_attn"] is not None:
            save_heatmap(stats["sample_attn"], hm_path, f"Self-attention ({tag}, party {args_cli.party_idx})")
        stats.pop("sample_attn", None)
        stats["checkpoint"] = str(ckpt.relative_to(ROOT)).replace("\\", "/")
        stats["heatmap"] = str(hm_path.relative_to(ROOT)).replace("\\", "/")
        results[tag] = stats
        print(f"{tag}: entropy={stats['mean_entropy']:.4f} max_w={stats['mean_max_weight']:.4f} "
              f"eff_n={stats['mean_effective_neighbors']:.2f}")

    summary = {
        "dataset": "gisette",
        "parties": cfg["parties"],
        "seed": cfg["seed"],
        "key_noise": cfg["key_noise"],
        "party_analyzed": args_cli.party_idx,
        "eval_mode": True,
        "max_batches": args_cli.max_batches,
        "nd0": results["nd0"],
        "nd01": results["nd01"],
        "delta_nd01_minus_nd0": {
            "mean_entropy": results["nd01"]["mean_entropy"] - results["nd0"]["mean_entropy"],
            "mean_max_weight": results["nd01"]["mean_max_weight"] - results["nd0"]["mean_max_weight"],
            "mean_effective_neighbors": (
                results["nd01"]["mean_effective_neighbors"] - results["nd0"]["mean_effective_neighbors"]
            ),
        },
        "interpretation": (
            "Higher entropy and effective_neighbors with ND suggest less peaked neighbor attention "
            "(less reliance on single spurious links). Computed on best-val checkpoints in eval mode."
        ),
    }

    json_path = OUT_DIR / "attention_stats.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_entropy_bar(summary, OUT_DIR / "entropy_comparison.png")
    print(f"Wrote {json_path}")
    print(f"Wrote {OUT_DIR / 'entropy_comparison.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
