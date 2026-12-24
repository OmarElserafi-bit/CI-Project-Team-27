"""
Milestone 2 — Step 5: Usefulness of Generated Images at 10% Labels (Youssef Khayrat, Team T27).

Protocol:
  - Fixed best Milestone 2 classifier (`SmallEfficientNet64`, random init) and fixed best optimiser.
  - Fixed 10% labelled `TRAIN` split (`data/splits/train_10pct_idx.json`, 1,170 images, 117/class).
  - Lower-FID generator from Table 2.3 (`ae_run3_latent256_best.pt`, d=256), reused via
    `src.m2_generation.load_ae`, `encode_all`, `fit_gaussian`, `sample_gaussian`, and `decode`.
  - Strict 10% label-budget compliance: per-class Gaussians (Ledoit-Wolf shrinkage for d=256)
    are fitted EXCLUSIVELY on the 10% labelled `TRAIN` codes (~117 per class), never touching
    the unlabelled 90% labels, `VAL`, or `TEST`.
  - Two ratios across 3 seeds (42, 123, 999) = 6 runs under the shared M1/M2 fair harness:
      * Ratio 0: real 10% labelled images only (1,170 images)
      * Ratio 1: real 10% labelled + 1 generated image per real labelled image, equal per class (2,340 images)
  - Statistical rule: real difference only if |Mean_1 - Mean_0| > max(SD_1, SD_0).
  - Outputs:
      * 6 run JSONs in `results/runs/m2_step5_ratio{0,1}_seed{s}.json`
      * Table 2.4 in `results/tables/table_2_4_synthetic_usefulness.{csv,md,json}`
      * Figure 8 in `results/figures/fig_m2_8_synthetic_usefulness.png`
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from src.m2_generation import decode, encode_all, fit_gaussian, load_ae, sample_gaussian
from src.m2_optimiser_study import build_classifier_by_name
from src.step_trainer_harness import (
    SHARED_10PCT_SEEDS,
    SHARED_BATCH_SIZE,
    SHARED_EVAL_EVERY_STEPS,
    SHARED_MAX_STEPS,
    SHARED_PATIENCE_EVALS,
    StepTrainer,
    StepTrainerConfig,
    build_fair_image_transforms,
    is_real_difference_3seeds,
    load_train_channel_stats,
)
from src.utils import (
    TEAM_DRIVE_URL,
    NPZImageDataset,
    PROJECT_ROOT,
    get_device,
    set_seed,
)


def load_10pct_indices(npz_path: Path, splits_dir: Path | None = None) -> list[int]:
    """Load the shared 10% labelled TRAIN subset indices."""
    with np.load(npz_path, allow_pickle=True) as data:
        if "train_10pct_idx" in data:
            return [int(i) for i in data["train_10pct_idx"].tolist()]
    s_dir = splits_dir if splits_dir is not None else (PROJECT_ROOT / "data" / "splits")
    idx_file = s_dir / "train_10pct_idx.json"
    if not idx_file.exists():
        raise FileNotFoundError(f"10% split index file not found at {idx_file}")
    return [int(i) for i in json.loads(idx_file.read_text(encoding="utf-8"))]


def compute_stat_summary(ratio1_scores: list[float], ratio0_scores: list[float]) -> dict[str, Any]:
    """Wrapper around `is_real_difference_3seeds` returning a flat dict with signed `diff`."""
    _, stats = is_real_difference_3seeds(ratio1_scores, ratio0_scores)
    out = dict(stats)
    out["diff"] = round(float(out["mean_a"]) - float(out["mean_b"]), 6)
    out["abs_diff"] = float(out["abs_mean_gap"])
    return out


class InMemoryRGBDataset(Dataset):
    """In-memory uint8 (N, H, W, 3) RGB dataset compatible with torchvision PIL transforms."""

    def __init__(self, images_uint8: np.ndarray, labels: np.ndarray, transform=None):
        assert images_uint8.ndim == 4 and images_uint8.shape[-1] == 3
        assert len(images_uint8) == len(labels)
        self.images = images_uint8
        self.labels = labels.astype(np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        img_np = self.images[idx]
        label = int(self.labels[idx])
        img = torch.from_numpy(img_np).permute(2, 0, 1).float().div(255.0)
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def generate_balanced_synthetic_from_10pct(
    ae_ckpt: Path,
    npz_path: Path,
    seed: int,
    class_cov: str = "ledoit",
    device: torch.device | str | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Fit per-class Gaussians EXCLUSIVELY on the 10% labelled TRAIN codes (~117/class),
    then sample and decode exactly 1 synthetic image per real labelled image (equal per class).

    Returns:
        syn_images_uint8: np.ndarray of shape (N_10pct, 64, 64, 3), dtype uint8
        syn_labels: np.ndarray of shape (N_10pct,), dtype int64
        meta: dict with generator metadata and per-class counts
    """
    dev = torch.device(device) if device is not None else get_device()
    ae_model, ae_cfg = load_ae(ae_ckpt, dev)

    # Load ONLY the 10% labelled split (plain [0,1] tensors, no augmentation)
    idx_10 = load_10pct_indices(npz_path)
    ds_10pct = NPZImageDataset(npz_path, split="train", subset_indices=idx_10, transform=None)
    y_10pct = ds_10pct.labels.astype(np.int64)
    z_10pct = encode_all(ae_model, ds_10pct, dev)

    rng = np.random.default_rng(seed)
    syn_imgs_list: list[np.ndarray] = []
    syn_lbls_list: list[np.ndarray] = []
    per_class_counts: dict[str, int] = {}

    classes = sorted(int(c) for c in np.unique(y_10pct))
    for c in classes:
        z_c = z_10pct[y_10pct == c]
        n_c = int(len(z_c))
        per_class_counts[str(c)] = n_c
        mu_c, L_c = fit_gaussian(z_c, kind=class_cov)
        z_syn = sample_gaussian(mu_c, L_c, n_c, rng)
        x_syn = decode(ae_model, z_syn, dev)  # (n_c, 3, 64, 64) in [0, 1]
        x_u8 = (
            x_syn.mul(255.0)
            .round()
            .clamp(0, 255)
            .byte()
            .permute(0, 2, 3, 1)
            .cpu()
            .numpy()
        )
        syn_imgs_list.append(x_u8)
        syn_lbls_list.append(np.full(n_c, c, dtype=np.int64))

    syn_images_uint8 = np.concatenate(syn_imgs_list, axis=0)
    syn_labels = np.concatenate(syn_lbls_list, axis=0)

    del ae_model
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    meta = {
        "ae_checkpoint": ae_ckpt.name,
        "latent_dim": int(ae_cfg["latent_dim"]),
        "class_cov": class_cov,
        "fitted_split": "train_10pct_only",
        "num_real_10pct": int(len(y_10pct)),
        "num_generated": int(len(syn_labels)),
        "per_class_counts": per_class_counts,
        "generation_seed": int(seed),
    }
    return syn_images_uint8, syn_labels, meta


def build_step5_optimizer(
    opt_key: str,
    params,
    lr: float,
    weight_decay: float | None = None,
) -> tuple[torch.optim.Optimizer, dict[str, Any]]:
    """Construct the fixed best optimiser for Step 5."""
    key = opt_key.lower()
    if key == "sgd_nesterov":
        wd = 5e-4 if weight_decay is None else float(weight_decay)
        kw = {"momentum": 0.9, "nesterov": True, "weight_decay": wd}
        return torch.optim.SGD(params, lr=lr, **kw), kw
    if key == "adamw":
        wd = 1e-2 if weight_decay is None else float(weight_decay)
        kw = {"betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": wd}
        return torch.optim.AdamW(params, lr=lr, **kw), kw
    if key == "adam":
        wd = 0.0 if weight_decay is None else float(weight_decay)
        kw = {"betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": wd}
        return torch.optim.Adam(params, lr=lr, **kw), kw
    if key == "nadam":
        wd = 0.0 if weight_decay is None else float(weight_decay)
        kw = {"betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": wd}
        return torch.optim.NAdam(params, lr=lr, **kw), kw
    if key == "rmsprop":
        wd = 0.0 if weight_decay is None else float(weight_decay)
        kw = {"alpha": 0.99, "eps": 1e-8, "momentum": 0.0, "weight_decay": wd}
        return torch.optim.RMSprop(params, lr=lr, **kw), kw
    raise ValueError(f"Unsupported optimiser {opt_key!r}.")


def plot_step5_usefulness(
    save_path: Path,
    ratio0_runs: list[dict[str, Any]],
    ratio1_runs: list[dict[str, Any]],
    val_stat: dict[str, Any],
    test_stat: dict[str, Any],
    arch_label: str,
) -> None:
    """Plot Figure 8: Ratio 0 vs Ratio 1 summary bars (3-seed mean +/- SD) & VAL F1 curves."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8), dpi=180)

    # Panel A: VAL and TEST Macro-F1 bars with +/- SD error bars & individual seed dots
    ax = axes[0]
    r0_val = [r["val_macro_f1"] * 100.0 for r in ratio0_runs]
    r1_val = [r["val_macro_f1"] * 100.0 for r in ratio1_runs]
    r0_test = [r["test_macro_f1"] * 100.0 for r in ratio0_runs]
    r1_test = [r["test_macro_f1"] * 100.0 for r in ratio1_runs]

    x = np.array([0.0, 1.0])
    width = 0.32
    m0 = [np.mean(r0_val), np.mean(r0_test)]
    s0 = [np.std(r0_val, ddof=1), np.std(r0_test, ddof=1)]
    m1 = [np.mean(r1_val), np.mean(r1_test)]
    s1 = [np.std(r1_val, ddof=1), np.std(r1_test, ddof=1)]

    bars0 = ax.bar(x - width / 2, m0, width, yerr=s0, capsize=5, color="#2563EB", alpha=0.86, label="Ratio 0: Real 10% Only (1,170 imgs)")
    bars1 = ax.bar(x + width / 2, m1, width, yerr=s1, capsize=5, color="#EA580C", alpha=0.86, label="Ratio 1: Real 10% + 1× Gen (2,340 imgs)")

    # Plot individual 3-seed points
    for i, vals in enumerate([r0_val, r0_test]):
        ax.scatter(np.full(len(vals), x[i] - width / 2), vals, color="#0F172A", s=26, zorder=5)
    for i, vals in enumerate([r1_val, r1_test]):
        ax.scatter(np.full(len(vals), x[i] + width / 2), vals, color="#0F172A", s=26, zorder=5)

    for b, m, s in zip(bars0, m0, s0):
        ax.text(b.get_x() + b.get_width() / 2, m + s + 1.2, f"{m:.1f}±{s:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    for b, m, s in zip(bars1, m1, s1):
        ax.text(b.get_x() + b.get_width() / 2, m + s + 1.2, f"{m:.1f}±{s:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(["VAL Macro-F1", "TEST Macro-F1"], fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Macro-F1 (%)")
    ax.set_ylim(0, min(100, max(m0 + m1) + 18))
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.0, loc="lower right")
    verdict_val = "REAL DIFF" if val_stat["is_real_difference"] else "NO REAL DIFF"
    verdict_test = "REAL DIFF" if test_stat["is_real_difference"] else "NO REAL DIFF"
    ax.set_title(
        f"{arch_label} at 10% Labels (3 Seeds)\n"
        f"VAL Δ={val_stat['diff']*100:+.2f}pp ({verdict_val}) | TEST Δ={test_stat['diff']*100:+.2f}pp ({verdict_test})",
        fontsize=9.6,
        fontweight="bold",
    )

    # Panel B: Mean +/- SD VAL Macro-F1 learning curves across 3 seeds
    ax2 = axes[1]
    for runs, color, label in [
        (ratio0_runs, "#2563EB", "Ratio 0 (Real 10% only)"),
        (ratio1_runs, "#EA580C", "Ratio 1 (Real 10% + 1× AE Run 3)"),
    ]:
        all_steps = sorted({int(h["step"]) for r in runs for h in r["history"]})
        curves = []
        for r in runs:
            step_map = {int(h["step"]): float(h["val_macro_f1"]) * 100.0 for h in r["history"]}
            last_v = 0.0
            row = []
            for st in all_steps:
                if st in step_map:
                    last_v = step_map[st]
                row.append(last_v)
            curves.append(row)
        arr = np.array(curves, dtype=np.float64)
        mean_c = arr.mean(axis=0)
        sd_c = arr.std(axis=0, ddof=1) if len(curves) > 1 else np.zeros_like(mean_c)
        ax2.plot(all_steps, mean_c, color=color, lw=2.3, label=label)
        ax2.fill_between(all_steps, mean_c - sd_c, mean_c + sd_c, color=color, alpha=0.16)

    ax2.set_title("VAL Macro-F1 Learning Curves (3-Seed Mean ± SD)", fontsize=10.0, fontweight="bold")
    ax2.set_xlabel("Training Steps (max_steps = 2,730)")
    ax2.set_ylabel("VAL Macro-F1 (%)")
    ax2.set_ylim(0, 100)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.3, loc="lower right")

    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_step5_study(
    npz_path: Path,
    ae_ckpt: Path,
    arch: str = "effnet",
    optimizer_key: str = "sgd_nesterov",
    lr: float = 0.05,
    weight_decay: float | None = None,
    dropout: float = 0.1,
    class_cov: str = "ledoit",
    seeds: tuple[int, ...] = SHARED_10PCT_SEEDS,
    max_steps: int = SHARED_MAX_STEPS,
    eval_every_steps: int = SHARED_EVAL_EVERY_STEPS,
    patience_evals: int = SHARED_PATIENCE_EVALS,
    batch_size: int = SHARED_BATCH_SIZE,
    member: str = "Youssef",
    ckpt_dir: Path | None = None,
    runs_dir: Path | None = None,
    tables_dir: Path | None = None,
    figures_dir: Path | None = None,
    checkpoints_csv: Path | None = None,
    register_ckpts: bool = False,
) -> dict[str, Any]:
    """Run the 6 Step 5 experiments (Ratio 0 vs Ratio 1 x 3 seeds) and emit Table 2.4 & Fig 8."""
    c_dir = ckpt_dir if ckpt_dir is not None else (PROJECT_ROOT / "checkpoints")
    r_dir = runs_dir if runs_dir is not None else (PROJECT_ROOT / "results" / "runs")
    t_dir = tables_dir if tables_dir is not None else (PROJECT_ROOT / "results" / "tables")
    f_dir = figures_dir if figures_dir is not None else (PROJECT_ROOT / "results" / "figures")
    t_dir.mkdir(parents=True, exist_ok=True)
    f_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    mean, std = load_train_channel_stats(npz_path)
    train_tf, eval_tf = build_fair_image_transforms(mean, std)

    idx_10 = load_10pct_indices(npz_path)
    real_10pct_ds = NPZImageDataset(npz_path, split="train", subset_indices=idx_10, transform=None)
    real_imgs_u8 = real_10pct_ds.images.copy()
    real_labels = real_10pct_ds.labels.astype(np.int64).copy()

    val_ds = NPZImageDataset(npz_path, split="val", transform=eval_tf)
    test_ds = NPZImageDataset(npz_path, split="test", transform=eval_tf)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    ratio_runs: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
    all_seed_rows: list[dict[str, Any]] = []

    for ratio in (0, 1):
        for seed in seeds:
            run_id = f"m2_step5_ratio{ratio}_seed{seed}"
            set_seed(seed)

            gen_meta: dict[str, Any] | None = None
            if ratio == 0:
                train_imgs = real_imgs_u8
                train_lbls = real_labels
            else:
                syn_imgs, syn_lbls, gen_meta = generate_balanced_synthetic_from_10pct(
                    ae_ckpt=ae_ckpt,
                    npz_path=npz_path,
                    seed=seed,
                    class_cov=class_cov,
                    device=device,
                )
                train_imgs = np.concatenate([real_imgs_u8, syn_imgs], axis=0)
                train_lbls = np.concatenate([real_labels, syn_lbls], axis=0)

            train_ds = InMemoryRGBDataset(train_imgs, train_lbls, transform=train_tf)
            gen = torch.Generator()
            gen.manual_seed(seed)
            train_loader = DataLoader(
                train_ds,
                batch_size=batch_size,
                shuffle=True,
                generator=gen,
                num_workers=0,
                pin_memory=(device.type == "cuda"),
            )

            set_seed(seed)
            model = build_classifier_by_name(arch, dropout=dropout, num_classes=10)
            optimizer, opt_kw = build_step5_optimizer(optimizer_key, model.parameters(), lr=lr, weight_decay=weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_steps)

            full_cfg = {
                "study": "M2_Step5_Synthetic_Usefulness_10pct",
                "architecture": arch,
                "dropout": dropout,
                "optimizer": optimizer_key,
                "lr": lr,
                "optimizer_kwargs": {k: list(v) if isinstance(v, tuple) else v for k, v in opt_kw.items()},
                "scheduler": "cosine",
                "synthetic_ratio": ratio,
                "num_real_train": int(len(real_labels)),
                "num_synthetic_train": int(len(train_lbls) - len(real_labels)),
                "num_total_train": int(len(train_lbls)),
                "generator_meta": gen_meta,
                "batch_size": batch_size,
                "max_steps": max_steps,
                "eval_every_steps": eval_every_steps,
                "patience_evals": patience_evals,
                "seed": seed,
            }

            trainer = StepTrainer(
                trainer_cfg=StepTrainerConfig(
                    run_id=run_id,
                    member=member,
                    milestone="M2",
                    model_name=f"SmallEfficientNet64_step5_r{ratio}_s{seed}",
                    seed=seed,
                    max_steps=max_steps,
                    eval_every_steps=eval_every_steps,
                    patience_evals=patience_evals,
                ),
                full_config_dict=full_cfg,
                ckpt_dir=c_dir,
                runs_dir=r_dir,
                checkpoints_csv=checkpoints_csv,
                register_ckpt=register_ckpts,
                cloud_url=TEAM_DRIVE_URL,
            )

            print(
                f"\n[Step 5] Starting {run_id} (ratio={ratio}, n_train={len(train_lbls)}, "
                f"arch={arch}, opt={optimizer_key}, lr={lr}, seed={seed}) ...",
                flush=True,
            )
            res = trainer.fit(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                optimizer=optimizer,
                scheduler=scheduler,
                test_loader=test_loader,
                device=device,
            )
            m = res["metrics"]
            print(
                f"  -> {run_id} done in {res['training_time_sec']:.1f}s | "
                f"VAL Acc={m['val_top1_acc']*100:.2f}% | VAL F1={m['val_macro_f1']:.4f} | "
                f"TEST Acc={m['test_top1_acc']*100:.2f}% | TEST F1={m['test_macro_f1']:.4f} | "
                f"best_step={m['best_step']}",
                flush=True,
            )

            entry = {
                "ratio": ratio,
                "seed": seed,
                "run_id": run_id,
                "num_real": int(len(real_labels)),
                "num_synthetic": int(len(train_lbls) - len(real_labels)),
                "best_step": int(m["best_step"]),
                "steps_completed": int(m["steps_completed"]),
                "val_top1_acc": float(m["val_top1_acc"]),
                "val_macro_f1": float(m["val_macro_f1"]),
                "test_top1_acc": float(m["test_top1_acc"]),
                "test_macro_f1": float(m["test_macro_f1"]),
                "training_time_sec": float(res["training_time_sec"]),
                "peak_gpu_memory_mb": float(res["peak_gpu_memory_mb"]),
                "history": res["history"],
            }
            ratio_runs[ratio].append(entry)
            all_seed_rows.append({k: v for k, v in entry.items() if k != "history"})

    val_stat = compute_stat_summary(
        [r["val_macro_f1"] for r in ratio_runs[1]],
        [r["val_macro_f1"] for r in ratio_runs[0]],
    )
    test_stat = compute_stat_summary(
        [r["test_macro_f1"] for r in ratio_runs[1]],
        [r["test_macro_f1"] for r in ratio_runs[0]],
    )
    val_acc_stat = compute_stat_summary(
        [r["val_top1_acc"] for r in ratio_runs[1]],
        [r["val_top1_acc"] for r in ratio_runs[0]],
    )
    test_acc_stat = compute_stat_summary(
        [r["test_top1_acc"] for r in ratio_runs[1]],
        [r["test_top1_acc"] for r in ratio_runs[0]],
    )

    summary = {
        "architecture": arch,
        "optimizer": optimizer_key,
        "lr": lr,
        "generator": ae_ckpt.name,
        "class_cov": class_cov,
        "fitted_on": "train_10pct_only",
        "seeds": list(seeds),
        "val_macro_f1_stat": val_stat,
        "test_macro_f1_stat": test_stat,
        "val_top1_acc_stat": val_acc_stat,
        "test_top1_acc_stat": test_acc_stat,
        "runs": all_seed_rows,
    }

    # Save Table 2.4 CSV, JSON, and Markdown
    csv_path = t_dir / "table_2_4_synthetic_usefulness.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_seed_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_seed_rows)

    json_path = t_dir / "table_2_4_synthetic_usefulness.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_path = t_dir / "table_2_4_synthetic_usefulness.md"
    lines = [
        "# Table 2.4 — Usefulness of Generated Images at 10% Labels (Step 5)",
        "",
        f"- **Classifier:** `SmallEfficientNet64` (`{arch}`, random init, dropout={dropout})",
        f"- **Optimiser:** `{optimizer_key}` (`lr={lr}`, cosine schedule, `max_steps={max_steps}`)",
        f"- **Generator:** `{ae_ckpt.name}` (lower-FID generator from Table 2.3; per-class `{class_cov}` Gaussians fitted on **10% labelled TRAIN codes only**)",
        "",
        "## Summary (3-Seed Mean ± SD)",
        "",
        "| Setting | Real Images | Generated Images | VAL Acc (%) | VAL Macro-F1 | TEST Acc (%) | TEST Macro-F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| Ratio 0 (Real 10% Only) | {len(real_labels):,} | 0 | "
        f"{val_acc_stat['mean_b']*100:.2f} ± {val_acc_stat['sd_b']*100:.2f} | "
        f"{val_stat['mean_b']:.4f} ± {val_stat['sd_b']:.4f} | "
        f"{test_acc_stat['mean_b']*100:.2f} ± {test_acc_stat['sd_b']*100:.2f} | "
        f"{test_stat['mean_b']:.4f} ± {test_stat['sd_b']:.4f} |",
        f"| Ratio 1 (Real 10% + 1× Generated) | {len(real_labels):,} | {len(real_labels):,} | "
        f"{val_acc_stat['mean_a']*100:.2f} ± {val_acc_stat['sd_a']*100:.2f} | "
        f"{val_stat['mean_a']:.4f} ± {val_stat['sd_a']:.4f} | "
        f"{test_acc_stat['mean_a']*100:.2f} ± {test_acc_stat['sd_a']*100:.2f} | "
        f"{test_stat['mean_a']:.4f} ± {test_stat['sd_a']:.4f} |",
        "",
        "## Statistical Significance Rule (`|Mean_1 - Mean_0| > max(SD_1, SD_0)`)",
        "",
        f"- **VAL Macro-F1:** `Δ = {val_stat['diff']:+.4f}`, `|Δ| = {val_stat['abs_diff']:.4f}` vs `max(SD) = {val_stat['max_sd']:.4f}` → **{'REAL DIFFERENCE' if val_stat['is_real_difference'] else 'NO REAL DIFFERENCE'}**",
        f"- **TEST Macro-F1:** `Δ = {test_stat['diff']:+.4f}`, `|Δ| = {test_stat['abs_diff']:.4f}` vs `max(SD) = {test_stat['max_sd']:.4f}` → **{'REAL DIFFERENCE' if test_stat['is_real_difference'] else 'NO REAL DIFFERENCE'}**",
        "",
        "## Per-Seed Breakdown (6 Runs)",
        "",
        "| Run ID | Ratio | Seed | Best Step | Time (s) | VAL Acc | VAL Macro-F1 | TEST Acc | TEST Macro-F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in all_seed_rows:
        lines.append(
            f"| `{r['run_id']}` | {r['ratio']} | {r['seed']} | {r['best_step']} | "
            f"{r['training_time_sec']:.1f} | {r['val_top1_acc']*100:.2f}% | {r['val_macro_f1']:.4f} | "
            f"{r['test_top1_acc']*100:.2f}% | {r['test_macro_f1']:.4f} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Save Figure 8
    fig_path = f_dir / "fig_m2_8_synthetic_usefulness.png"
    plot_step5_usefulness(
        save_path=fig_path,
        ratio0_runs=ratio_runs[0],
        ratio1_runs=ratio_runs[1],
        val_stat=val_stat,
        test_stat=test_stat,
        arch_label="SmallEfficientNet64",
    )

    return {
        "csv_path": str(csv_path),
        "md_path": str(md_path),
        "json_path": str(json_path),
        "fig_path": str(fig_path),
        "val_macro_f1_stat": val_stat,
        "test_macro_f1_stat": test_stat,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Milestone 2 Step 5: Synthetic Usefulness at 10% Labels (Youssef)")
    parser.add_argument("--npz", type=Path, default=PROJECT_ROOT / "data" / "imagenet10_64x64.npz")
    parser.add_argument("--ae-ckpt", type=Path, default=PROJECT_ROOT / "checkpoints" / "ae_run3_latent256_best.pt")
    parser.add_argument("--arch", type=str, default="effnet")
    parser.add_argument("--optimizer", type=str, default="sgd_nesterov")
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--class-cov", type=str, default="ledoit", choices=["ledoit", "diag", "full"])
    parser.add_argument("--register-ckpts", action="store_true")
    args = parser.parse_args()

    res = run_step5_study(
        npz_path=args.npz,
        ae_ckpt=args.ae_ckpt,
        arch=args.arch,
        optimizer_key=args.optimizer,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        class_cov=args.class_cov,
        register_ckpts=args.register_ckpts,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
