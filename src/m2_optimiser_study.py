"""
Milestone 2 — Step 2, Reusable Five-Optimiser Controlled Study Harness (Omar Elserafi & Moaz, Team T27).

Follows Milestone 2 Autoencoder Slides (Slides 15-18, 39-40) & TA Guidance:
  "To save time, do the optimizers study on the best classifier."

Streamlined Slides Protocol (15 LR-sweep runs + 2 extra seeds on overall best = 17 runs total):
  1. Five optimisers, 3 log-spaced learning rates each (all other settings fixed):
       - SGD + Nesterov (momentum=0.9, nesterov=True, weight_decay=5e-4) : LRs [0.01, 0.03, 0.1]
       - RMSprop        (alpha=0.99, eps=1e-8, weight_decay=0.0)         : LRs [1e-4, 3e-4, 1e-3]
       - Adam           (betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0) : LRs [3e-4, 1e-3, 3e-3]
       - NAdam          (betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0) : LRs [3e-4, 1e-3, 3e-3]
       - AdamW          (betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2): LRs [3e-4, 1e-3, 3e-3]
  2. Division of labour once Step 1 locks the winning classifier (ResNet vs EfficientNet vs ViT):
       - Omar runs:  --optimizers sgd_nesterov adamw   (6 sweep runs)
       - Moaz runs:  --optimizers rmsprop adam nadam   (9 sweep runs)
     Then run `--finalize-best` to repeat the single overall best setting with seeds [123, 999]
     (3 seeds total), evaluate the highest-VAL seed ONCE on TEST, and generate Table 2.2 & Fig 2!
  3. Reported metrics per Slide 18:
       - Best VAL Top-1 Accuracy & Macro-F1 (mean ± SD over 3 seeds for overall best)
       - `steps_to_90pct_best_val_acc`: training steps needed to reach >= 90% of own best VAL acc
       - Training time & peak VRAM
       - Two-panel Figure: (a) VAL accuracy vs. learning rate, (b) training curves of best setting per optimiser.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.m2_resnet import SmallResNet64
from src.step_trainer_harness import (
    SHARED_10PCT_SEEDS,
    SHARED_BATCH_SIZE,
    SHARED_EVAL_EVERY_STEPS,
    SHARED_MAX_STEPS,
    SHARED_PATIENCE_EVALS,
    StepTrainer,
    StepTrainerConfig,
    build_fair_image_transforms,
    evaluate_image_classifier,
    load_train_channel_stats,
)
from src.utils import (
    TEAM_DRIVE_URL,
    NPZImageDataset,
    PROJECT_ROOT,
    count_parameters,
    get_device,
    register_checkpoint,
    save_run_record,
    set_seed,
)


# Default Slide 17 learning-rate grids (3 log-spaced LRs per optimiser, justified by family scale)
OPTIMISER_SPECS: dict[str, dict[str, Any]] = {
    "sgd_nesterov": {
        "display_name": "SGD + Nesterov",
        "owner": "Omar",
        "lrs": [0.01, 0.03, 0.1],
        "kwargs": {"momentum": 0.9, "nesterov": True, "weight_decay": 5e-4},
    },
    "rmsprop": {
        "display_name": "RMSprop",
        "owner": "Moaz",
        "lrs": [1e-4, 3e-4, 1e-3],
        "kwargs": {"alpha": 0.99, "eps": 1e-8, "momentum": 0.0, "weight_decay": 0.0},
    },
    "adam": {
        "display_name": "Adam",
        "owner": "Moaz",
        "lrs": [3e-4, 1e-3, 3e-3],
        "kwargs": {"betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.0},
    },
    "nadam": {
        "display_name": "NAdam",
        "owner": "Moaz",
        "lrs": [3e-4, 1e-3, 3e-3],
        "kwargs": {"betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.0},
    },
    "adamw": {
        "display_name": "AdamW",
        "owner": "Omar",
        "lrs": [3e-4, 1e-3, 3e-3],
        "kwargs": {"betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 1e-2},
    },
}


def build_optimiser(
    opt_key: str,
    params,
    lr: float,
) -> torch.optim.Optimizer:
    """Construct one of the five Milestone 2 Step 2 optimisers with fixed documented defaults."""
    key = opt_key.lower()
    if key not in OPTIMISER_SPECS:
        raise ValueError(f"Unknown optimiser {opt_key!r}. Choose from {list(OPTIMISER_SPECS)}.")
    kw = dict(OPTIMISER_SPECS[key]["kwargs"])

    if key == "sgd_nesterov":
        return torch.optim.SGD(params, lr=lr, **kw)
    if key == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr, **kw)
    if key == "adam":
        return torch.optim.Adam(params, lr=lr, **kw)
    if key == "nadam":
        return torch.optim.NAdam(params, lr=lr, **kw)
    if key == "adamw":
        return torch.optim.AdamW(params, lr=lr, **kw)
    raise AssertionError("Unreachable")


def compute_steps_to_90pct(history: list[dict[str, Any]]) -> int:
    """
    Slide 18 metric: number of training steps required to first reach >= 90% of
    a run's own best VAL top-1 accuracy.
    """
    if not history:
        return 0
    best_acc = max(float(h["val_top1_acc"]) for h in history)
    target = 0.90 * best_acc
    for h in history:
        if float(h["val_top1_acc"]) >= target - 1e-12:
            return int(h["step"])
    return int(history[-1]["step"])


def build_classifier_by_name(arch: str, dropout: float = 0.1, num_classes: int = 10) -> nn.Module:
    """
    Factory for the winning Step 1 classifier.
    Supports Omar's `resnet` (`SmallResNet64`), Moaz's `effnet` (`SmallEfficientNet64`),
    and Youssef's `vit` (`SmallViT64`).
    """
    name = arch.lower()
    if name in {"resnet", "smallresnet64"}:
        return SmallResNet64(num_classes=num_classes, dropout=dropout)
    if name in {"effnet", "efficientnet", "smallefficientnet64"}:
        from src.m2_effnet import SmallEfficientNet64

        return SmallEfficientNet64(num_classes=num_classes, dropout=dropout)
    if name in {"vit", "smallvit64"}:
        from src.m2_vit import SmallViT64

        return SmallViT64(num_classes=num_classes, dropout=dropout)
    raise NotImplementedError(
        f"Architecture {arch!r} is not registered in build_classifier_by_name(). "
        "Choose from 'resnet', 'effnet', or 'vit'."
    )


def format_lr_tag(lr: float) -> str:
    """Safe filename tag for learning rates (e.g., 0.0003 -> '3e-4', 0.03 -> '0p03')."""
    if lr < 1e-2:
        return f"{lr:.0e}".replace("-0", "-")
    return str(lr).replace(".", "p")


def run_optimiser_sweep(
    arch: str,
    optimizers: list[str],
    npz_path: Path,
    dropout: float = 0.1,
    member: str = "Omar",
    max_steps: int = SHARED_MAX_STEPS,
    eval_every_steps: int = SHARED_EVAL_EVERY_STEPS,
    patience_evals: int = SHARED_PATIENCE_EVALS,
    batch_size: int = SHARED_BATCH_SIZE,
    seed: int = 42,
    ckpt_dir: Path | None = None,
    runs_dir: Path | None = None,
    model_factory: Callable[[], nn.Module] | None = None,
) -> list[dict[str, Any]]:
    """Run the 3-LR sweep for each requested optimiser on the winning Step 1 classifier."""
    c_dir = ckpt_dir if ckpt_dir is not None else (PROJECT_ROOT / "checkpoints")
    r_dir = runs_dir if runs_dir is not None else (PROJECT_ROOT / "results" / "runs")
    device = get_device()
    mean, std = load_train_channel_stats(npz_path)
    train_tf, eval_tf = build_fair_image_transforms(mean, std)

    train_ds = NPZImageDataset(npz_path, split="train", transform=train_tf)
    val_ds = NPZImageDataset(npz_path, split="val", transform=eval_tf)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    summaries: list[dict[str, Any]] = []
    for opt_key in optimizers:
        spec = OPTIMISER_SPECS[opt_key]
        for lr in spec["lrs"]:
            lr_tag = format_lr_tag(lr)
            run_id = f"m2_opt_{arch}_{opt_key}_lr{lr_tag}_s{seed}"
            existing_json = r_dir / f"{run_id}.json"
            existing_ckpt = c_dir / f"{run_id}_best.pt"
            if existing_json.exists() and existing_ckpt.exists():
                prev = json.loads(existing_json.read_text(encoding="utf-8"))
                if prev.get("status") == "completed":
                    pm = prev.get("metrics", {})
                    print(
                        f"\n[Optimiser Sweep] Skipping completed {run_id} "
                        f"(VAL Acc={pm.get('val_top1_acc', 0)*100:.2f}% | VAL F1={pm.get('val_macro_f1', 0):.4f})",
                        flush=True,
                    )
                    summaries.append(
                        {
                            "run_id": run_id,
                            "optimizer": opt_key,
                            "display_name": spec["display_name"],
                            "lr": lr,
                            "seed": seed,
                            "val_top1_acc": pm.get("val_top1_acc", 0.0),
                            "val_macro_f1": pm.get("val_macro_f1", 0.0),
                            "steps_to_90pct_best_val_acc": pm.get("steps_to_90pct_best_val_acc", 0),
                            "training_time_sec": prev.get("training_time_sec", 0.0),
                            "peak_gpu_memory_mb": prev.get("peak_gpu_memory_mb", 0.0),
                        }
                    )
                    continue
            set_seed(seed)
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

            model = model_factory() if model_factory is not None else build_classifier_by_name(arch, dropout=dropout)
            optimizer = build_optimiser(opt_key, model.parameters(), lr=lr)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_steps)

            full_cfg = {
                "study": "M2_Step2_Optimiser_Sweep",
                "architecture": arch,
                "dropout": dropout,
                "optimizer": opt_key,
                "optimizer_display": spec["display_name"],
                "lr": lr,
                "optimizer_kwargs": {k: list(v) if isinstance(v, tuple) else v for k, v in spec["kwargs"].items()},
                "scheduler": "cosine",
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
                    model_name=f"{arch}_{opt_key}_lr{lr_tag}",
                    seed=seed,
                    max_steps=max_steps,
                    eval_every_steps=eval_every_steps,
                    patience_evals=patience_evals,
                ),
                full_config_dict=full_cfg,
                ckpt_dir=c_dir,
                runs_dir=r_dir,
                register_ckpt=False,
                cloud_url=TEAM_DRIVE_URL,
            )

            print(f"\n[Optimiser Sweep] Running {run_id} ({spec['display_name']}, lr={lr}) ...", flush=True)
            try:
                res = trainer.fit(
                    model=model,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    test_loader=None,
                    device=device,
                )
            except FloatingPointError as exc:
                print(f"  -> {run_id} FAILED ({exc}); continuing remaining runs.", flush=True)
                summaries.append(
                    {
                        "run_id": run_id,
                        "optimizer": opt_key,
                        "display_name": spec["display_name"],
                        "lr": lr,
                        "seed": seed,
                        "status": "failed",
                        "error": str(exc),
                    }
                )
                continue

            steps_90 = compute_steps_to_90pct(res["history"])
            # Update saved JSON record with steps_to_90pct for Table 2.2 automation
            run_json_path = r_dir / f"{run_id}.json"
            if run_json_path.exists():
                blob = json.loads(run_json_path.read_text(encoding="utf-8"))
                blob["metrics"]["steps_to_90pct_best_val_acc"] = steps_90
                run_json_path.write_text(json.dumps(blob, indent=2), encoding="utf-8")

            m = res["metrics"]
            print(
                f"  -> {run_id}: VAL Acc={m['val_top1_acc']*100:.2f}% | "
                f"VAL F1={m['val_macro_f1']:.4f} | steps_to_90%={steps_90} | time={res['training_time_sec']:.1f}s",
                flush=True,
            )
            summaries.append(
                {
                    "run_id": run_id,
                    "optimizer": opt_key,
                    "display_name": spec["display_name"],
                    "lr": lr,
                    "seed": seed,
                    "val_top1_acc": m["val_top1_acc"],
                    "val_macro_f1": m["val_macro_f1"],
                    "steps_to_90pct_best_val_acc": steps_90,
                    "training_time_sec": res["training_time_sec"],
                    "peak_gpu_memory_mb": res["peak_gpu_memory_mb"],
                }
            )
    return summaries


def finalize_optimiser_study(
    arch: str,
    npz_path: Path,
    dropout: float = 0.1,
    member: str = "Omar",
    seeds: list[int] | None = None,
    runs_dir: Path | None = None,
    ckpt_dir: Path | None = None,
    tables_dir: Path | None = None,
    figures_dir: Path | None = None,
    checkpoints_csv: Path | None = None,
) -> dict[str, Any]:
    """
    Aggregate all completed `m2_opt_{arch}_*_s42.json` sweep runs across all 5 optimisers,
    identify the single overall best (optimiser, lr) by VAL Macro-F1, repeat it with the
    remaining seeds (123, 999), evaluate the best seed ONCE on TEST, and generate
    Table 2.2 + Slide 18 / Slide 40 Fig 2.
    """
    r_dir = runs_dir if runs_dir is not None else (PROJECT_ROOT / "results" / "runs")
    c_dir = ckpt_dir if ckpt_dir is not None else (PROJECT_ROOT / "checkpoints")
    t_dir = tables_dir if tables_dir is not None else (PROJECT_ROOT / "results" / "tables")
    f_dir = figures_dir if figures_dir is not None else (PROJECT_ROOT / "results" / "figures")
    t_dir.mkdir(parents=True, exist_ok=True)
    f_dir.mkdir(parents=True, exist_ok=True)

    target_seeds = seeds if seeds is not None else list(SHARED_10PCT_SEEDS)
    sweep_records: list[dict[str, Any]] = []
    for p in sorted(r_dir.glob(f"m2_opt_{arch}_*_s42.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        if rec.get("status") == "completed":
            sweep_records.append(rec)

    if not sweep_records:
        raise FileNotFoundError(f"No completed sweep JSON records matching m2_opt_{arch}_*_s42.json in {r_dir}")

    # Pick overall best (optimizer, lr) by VAL Macro-F1
    best_rec = max(sweep_records, key=lambda r: float(r["metrics"]["val_macro_f1"]))
    best_opt = str(best_rec["config"]["optimizer"])
    best_lr = float(best_rec["config"]["lr"])
    best_lr_tag = format_lr_tag(best_lr)

    # Run +2 extra seeds for the overall best setting (Slide 17)
    seed_records: list[dict[str, Any]] = [best_rec]
    for extra_seed in target_seeds:
        if extra_seed == 42:
            continue
        extra_id = f"m2_opt_{arch}_{best_opt}_lr{best_lr_tag}_s{extra_seed}"
        extra_path = r_dir / f"{extra_id}.json"
        if not extra_path.exists():
            # Temporarily override lr grid to run just the winning lr
            orig_lrs = list(OPTIMISER_SPECS[best_opt]["lrs"])
            try:
                OPTIMISER_SPECS[best_opt]["lrs"] = [best_lr]
                run_optimiser_sweep(
                    arch=arch,
                    optimizers=[best_opt],
                    npz_path=npz_path,
                    dropout=dropout,
                    member=member,
                    seed=extra_seed,
                    ckpt_dir=c_dir,
                    runs_dir=r_dir,
                )
            finally:
                OPTIMISER_SPECS[best_opt]["lrs"] = orig_lrs
        seed_records.append(json.loads(extra_path.read_text(encoding="utf-8")))

    val_accs = [float(r["metrics"]["val_top1_acc"]) for r in seed_records]
    val_f1s = [float(r["metrics"]["val_macro_f1"]) for r in seed_records]
    mean_acc, sd_acc = float(np.mean(val_accs)), float(np.std(val_accs, ddof=1)) if len(val_accs) > 1 else 0.0
    mean_f1, sd_f1 = float(np.mean(val_f1s)), float(np.std(val_f1s, ddof=1)) if len(val_f1s) > 1 else 0.0

    # Highest-VAL seed run -> evaluated ONCE on TEST ("the best classifier", Slide 17)
    best_seed_rec = max(seed_records, key=lambda r: float(r["metrics"]["val_macro_f1"]))
    best_seed_ckpt = c_dir / f"{best_seed_rec['run_id']}_best.pt"
    if not best_seed_ckpt.exists():
        # If the winning s42 checkpoint was run on another teammate's machine, materialize it locally
        orig_lrs = list(OPTIMISER_SPECS[best_opt]["lrs"])
        try:
            OPTIMISER_SPECS[best_opt]["lrs"] = [best_lr]
            run_optimiser_sweep(
                arch=arch,
                optimizers=[best_opt],
                npz_path=npz_path,
                dropout=dropout,
                member=member,
                seed=int(best_seed_rec.get("seed", 42)),
                ckpt_dir=c_dir,
                runs_dir=r_dir,
            )
        finally:
            OPTIMISER_SPECS[best_opt]["lrs"] = orig_lrs
    canonical_id = f"m2_best_classifier_{arch}_{best_opt}"
    canonical_ckpt = c_dir / f"{canonical_id}.pt"
    shutil.copy2(best_seed_ckpt, canonical_ckpt)

    device = get_device()
    mean, std = load_train_channel_stats(npz_path)
    _, eval_tf = build_fair_image_transforms(mean, std)
    test_loader = DataLoader(NPZImageDataset(npz_path, split="test", transform=eval_tf), batch_size=SHARED_BATCH_SIZE, shuffle=False)

    blob = torch.load(canonical_ckpt, map_location=device, weights_only=False)
    model = build_classifier_by_name(arch, dropout=dropout).to(device)
    model.load_state_dict(blob["model_state_dict"])
    test_eval = evaluate_image_classifier(model, test_loader, device=device)

    sha256_hash = register_checkpoint(
        checkpoint_path=canonical_ckpt,
        checkpoint_id=f"ckpt_{canonical_id}",
        run_id=canonical_id,
        member=member,
        milestone="M2",
        model_name=f"{arch}_best_{best_opt}_lr{best_lr_tag}",
        val_metric_name="val_macro_f1",
        val_metric_value=float(best_seed_rec["metrics"]["val_macro_f1"]),
        cloud_url=TEAM_DRIVE_URL,
        csv_path=checkpoints_csv,
    )

    # Assemble Table 2.2 CSV
    rows: list[dict[str, Any]] = []
    for rec in sweep_records:
        c = rec["config"]
        m = rec["metrics"]
        is_winner = (c["optimizer"] == best_opt) and (abs(float(c["lr"]) - best_lr) < 1e-12)
        steps_90 = m.get("steps_to_90pct_best_val_acc") or compute_steps_to_90pct(rec.get("history", []))
        rows.append(
            {
                "optimizer": c["optimizer_display"],
                "lr": c["lr"],
                "val_top1_acc": m["val_top1_acc"],
                "val_macro_f1": m["val_macro_f1"],
                "val_acc_3seed_mean_sd": f"{mean_acc*100:.2f} ± {sd_acc*100:.2f}%" if is_winner else "",
                "val_f1_3seed_mean_sd": f"{mean_f1:.4f} ± {sd_f1:.4f}" if is_winner else "",
                "steps_to_90pct_best_val_acc": steps_90,
                "training_time_sec": rec["training_time_sec"],
                "test_top1_acc": test_eval["top1_acc"] if is_winner else "",
                "test_macro_f1": test_eval["macro_f1"] if is_winner else "",
                "best_overall": is_winner,
            }
        )

    table_csv = t_dir / "table_2_2_optimisers.csv"
    with open(table_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Plot Slide 18 / Slide 40 Fig 2: (left) VAL Acc vs LR, (right) Best curve per optimiser
    plot_optimiser_figures(sweep_records, f_dir / "fig_m2_optimisers_study.png")

    return {
        "best_optimizer": best_opt,
        "best_lr": best_lr,
        "val_acc_3seed": (mean_acc, sd_acc),
        "val_f1_3seed": (mean_f1, sd_f1),
        "test_top1_acc": test_eval["top1_acc"],
        "test_macro_f1": test_eval["macro_f1"],
        "checkpoint_sha256": sha256_hash,
        "table_csv": str(table_csv),
    }


def plot_optimiser_figures(sweep_records: list[dict[str, Any]], save_path: Path) -> None:
    """Generate Slide 18 & Slide 40 Fig 2: VAL acc vs LR (log scale) + best setting curves."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    by_opt: dict[str, list[dict[str, Any]]] = {}
    for r in sweep_records:
        by_opt.setdefault(r["config"]["optimizer"], []).append(r)

    palette = {
        "sgd_nesterov": "#1f77b4",
        "rmsprop": "#9467bd",
        "adam": "#2ca02c",
        "nadam": "#d97706",
        "adamw": "#dc2626",
    }

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=180)
    for opt_key, recs in by_opt.items():
        recs_sorted = sorted(recs, key=lambda r: float(r["config"]["lr"]))
        lrs = [float(r["config"]["lr"]) for r in recs_sorted]
        accs = [float(r["metrics"]["val_top1_acc"]) * 100.0 for r in recs_sorted]
        color = palette.get(opt_key, "#333333")
        disp = OPTIMISER_SPECS.get(opt_key, {}).get("display_name", opt_key)

        axes[0].plot(lrs, accs, marker="o", lw=2.0, color=color, label=disp)

        best_r = max(recs_sorted, key=lambda r: float(r["metrics"]["val_macro_f1"]))
        hist = best_r.get("history", [])
        if hist:
            steps = [h["step"] for h in hist]
            val_curve = [float(h["val_top1_acc"]) * 100.0 for h in hist]
            s90 = best_r["metrics"].get("steps_to_90pct_best_val_acc") or compute_steps_to_90pct(hist)
            axes[1].plot(
                steps,
                val_curve,
                lw=2.0,
                color=color,
                label=f"{disp} (lr={best_r['config']['lr']}, 90%@{s90} steps)",
            )

    axes[0].set_xscale("log")
    axes[0].set_title("VAL Top-1 Accuracy vs. Learning Rate (Log Scale)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Learning Rate (log scale)")
    axes[0].set_ylabel("Best VAL Top-1 Accuracy (%)")
    axes[0].grid(True, which="both", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8.5)

    axes[1].set_title("VAL Accuracy Curves — Best Setting per Optimiser", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Training Steps")
    axes[1].set_ylabel("VAL Top-1 Accuracy (%)")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8.2, loc="lower right")

    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Milestone 2 Step 2: Five-Optimiser Controlled Study")
    parser.add_argument("--arch", type=str, default="resnet", help="Winning Step 1 architecture (resnet|effnet|vit)")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--member", type=str, default="Omar")
    parser.add_argument(
        "--optimizers",
        nargs="+",
        default=["sgd_nesterov", "adamw"],
        help="Optimisers to sweep (or 'all'). Omar: sgd_nesterov adamw | Moaz: rmsprop adam nadam",
    )
    parser.add_argument("--finalize-best", action="store_true", help="Run +2 seeds on overall winner & build Table 2.2")
    parser.add_argument("--npz", type=Path, default=PROJECT_ROOT / "data" / "imagenet10_64x64.npz")
    args = parser.parse_args()

    if args.finalize_best:
        out = finalize_optimiser_study(
            arch=args.arch,
            npz_path=args.npz,
            dropout=args.dropout,
            member=args.member,
        )
        print(json.dumps(out, indent=2))
        return

    opts = list(OPTIMISER_SPECS.keys()) if "all" in args.optimizers else args.optimizers
    run_optimiser_sweep(
        arch=args.arch,
        optimizers=opts,
        npz_path=args.npz,
        dropout=args.dropout,
        member=args.member,
    )


if __name__ == "__main__":
    main()
