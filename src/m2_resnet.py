"""
Milestone 2 — Step 1, Classifier 1 (Omar Elserafi, Team T27):
From-Scratch 64x64 Residual Network (`SmallResNet64`) + 4-Trial Controlled Study.

Follows Milestone 2 Autoencoder Slides (Slides 4-7, 14, 39-41):
  - Architecture: 18 weighted layers adapted to 64x64 RGB (no 7x7 stride-2 stem / no maxpool):
      Stem   : Conv 3x3 (3 -> 32, stride 1) + BN + ReLU                 -> 32 x 64 x 64
      Stage 1: 2 Basic Residual Blocks (32 -> 32, stride 1)             -> 32 x 64 x 64
      Stage 2: 2 Basic Residual Blocks (32 -> 64, stride 2 on block 1)  -> 64 x 32 x 32
      Stage 3: 2 Basic Residual Blocks (64 -> 128, stride 2 on block 1) -> 128 x 16 x 16
      Stage 4: 2 Basic Residual Blocks (128 -> 256, stride 2 on block 1)-> 256 x 8 x 8
      Head   : Global Average Pool -> 256 -> Dropout -> Linear(256, 10) -> 10 logits
    Total trainable parameters: ~2.80M (100% random initialization; zero pretrained weights).
  - Protocol (identical to Milestone 1):
      * Fixed budget: max_steps = 2730 (steps, NOT epochs), batch_size = 128
      * Identical augmentation: RandomHorizontalFlip + RandomCrop(64, pad=4) + TRAIN-only norm
      * Identical early stopping on VAL Macro-F1 (eval_every = 91 steps, patience = 8)
      * At most 4 hyperparameter trials at 100% labels; ALL 4 trials logged to results/runs/
      * TEST evaluated ONCE on the single winning trial selected strictly by VAL Macro-F1.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.step_trainer_harness import (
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


class ResidualBlock(nn.Module):
    """
    Standard 2-conv residual block (Slide 6):
      main path : Conv3x3 -> BN -> ReLU -> Conv3x3 -> BN
      skip path : identity (if shape matches) or 1x1 Conv(stride) + BN
      output    : ReLU(F(x) + skip(x))
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.relu(out + self.shortcut(x))
        return out


class SmallResNet64(nn.Module):
    """
    18-weight-layer Residual Network adapted for 64x64 RGB images (Slide 7).
    1 (stem) + 4 stages * 2 blocks * 2 convs (16) + 1 (linear head) = 18 weighted layers.
    """

    def __init__(
        self,
        num_classes: int = 10,
        channels: tuple[int, int, int, int] = (32, 64, 128, 256),
        blocks_per_stage: tuple[int, int, int, int] = (2, 2, 2, 2),
        dropout: float = 0.0,
    ):
        super().__init__()
        c1, c2, c3, c4 = channels
        b1, b2, b3, b4 = blocks_per_stage

        self.num_classes = num_classes
        self.channels = tuple(channels)
        self.blocks_per_stage = tuple(blocks_per_stage)
        self.dropout_p = float(dropout)

        # Stem keeps full 64x64 spatial resolution (unlike ImageNet-224 ResNet's 7x7/s2 + maxpool)
        self.stem = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
        )
        self.stage1 = self._make_stage(c1, c1, num_blocks=b1, first_stride=1)  # 64x64
        self.stage2 = self._make_stage(c1, c2, num_blocks=b2, first_stride=2)  # 32x32
        self.stage3 = self._make_stage(c2, c3, num_blocks=b3, first_stride=2)  # 16x16
        self.stage4 = self._make_stage(c3, c4, num_blocks=b4, first_stride=2)  # 8x8

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=self.dropout_p) if self.dropout_p > 0 else nn.Identity()
        self.fc = nn.Linear(c4, num_classes)

        self._init_weights()

    @staticmethod
    def _make_stage(in_ch: int, out_ch: int, num_blocks: int, first_stride: int) -> nn.Sequential:
        layers = [ResidualBlock(in_ch, out_ch, stride=first_stride)]
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock(out_ch, out_ch, stride=1))
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        """He / Kaiming random initialization from scratch (zero pretrained weights)."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.avgpool(x).flatten(1)
        x = self.dropout(x)
        return self.fc(x)


def build_trial_optimizer_and_scheduler(
    model: nn.Module,
    trial_cfg: dict[str, Any],
    max_steps: int,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler | None]:
    opt_name = str(trial_cfg.get("optimizer", "adamw")).lower()
    lr = float(trial_cfg["lr"])
    wd = float(trial_cfg.get("weight_decay", 1e-4))

    if opt_name == "adamw":
        optimizer: torch.optim.Optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=wd
        )
    elif opt_name == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    elif opt_name in {"sgd", "sgd_nesterov"}:
        momentum = float(trial_cfg.get("momentum", 0.9))
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=momentum,
            nesterov=(opt_name == "sgd_nesterov"),
            weight_decay=wd,
        )
    else:
        raise ValueError(f"Unsupported trial optimizer: {opt_name!r}")

    sched_name = str(trial_cfg.get("scheduler", "cosine")).lower()
    if sched_name == "cosine":
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = (
            torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_steps)
        )
    elif sched_name in {"none", ""}:
        scheduler = None
    else:
        raise ValueError(f"Unsupported scheduler: {sched_name!r}")
    return optimizer, scheduler


def plot_resnet_architecture_diagram(save_path: Path, model: SmallResNet64) -> None:
    """Draw a clean block diagram of SmallResNet64 showing tensor shapes & parameter counts."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    stages = [
        ("Input\nImage", "3 × 64 × 64", "0", "#EEF2F7", "#4A607A"),
        ("Stem\nConv 3×3 + BN + ReLU", "32 × 64 × 64", f"{count_parameters(model.stem)['total']:,}", "#DCEBFA", "#1F5A99"),
        ("Stage 1\n2× ResBlock (s=1)", "32 × 64 × 64", f"{count_parameters(model.stage1)['total']:,}", "#D6E8F8", "#1F5A99"),
        ("Stage 2\n2× ResBlock (s=2)", "64 × 32 × 32", f"{count_parameters(model.stage2)['total']:,}", "#CBE0F5", "#1F5A99"),
        ("Stage 3\n2× ResBlock (s=2)", "128 × 16 × 16", f"{count_parameters(model.stage3)['total']:,}", "#BFD8F2", "#1F5A99"),
        ("Stage 4\n2× ResBlock (s=2)", "256 × 8 × 8", f"{count_parameters(model.stage4)['total']:,}", "#B3D0EE", "#1F5A99"),
        ("Global AvgPool\n+ Dropout + FC", "256 → 10 logits", f"{count_parameters(model.fc)['total']:,}", "#FCE5D2", "#B84A0C"),
    ]
    total_params = count_parameters(model)["total"]

    fig, ax = plt.subplots(figsize=(14.5, 4.0), dpi=180)
    ax.set_xlim(0, 15.2)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    x_positions = [0.2 + i * 2.12 for i in range(len(stages))]
    box_w, box_h, box_y = 1.78, 1.85, 1.15

    for i, (title, shape_txt, p_txt, facecolor, edgecolor) in enumerate(stages):
        x = x_positions[i]
        box = FancyBboxPatch(
            (x, box_y),
            box_w,
            box_h,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            linewidth=1.5,
            edgecolor=edgecolor,
            facecolor=facecolor,
        )
        ax.add_patch(box)
        ax.text(x + box_w / 2, box_y + 1.32, title, ha="center", va="center", fontsize=8.5, fontweight="bold", color="#1A2433")
        ax.text(x + box_w / 2, box_y + 0.65, shape_txt, ha="center", va="center", fontsize=8.2, color="#2D3B4E", family="monospace")
        ax.text(x + box_w / 2, box_y + 0.24, f"params: {p_txt}", ha="center", va="center", fontsize=7.6, color="#556270")

        # Forward arrow to next block
        if i < len(stages) - 1:
            ax.annotate(
                "",
                xy=(x_positions[i + 1] - 0.04, box_y + box_h / 2),
                xytext=(x + box_w + 0.04, box_y + box_h / 2),
                arrowprops=dict(arrowstyle="->", color="#334155", lw=1.6),
            )

        # Curved skip-connection arc above residual stages 1..4
        if 2 <= i <= 5:
            ax.annotate(
                "",
                xy=(x + box_w - 0.12, box_y + box_h + 0.08),
                xytext=(x + 0.12, box_y + box_h + 0.08),
                arrowprops=dict(arrowstyle="->", color="#C05621", lw=1.5, connectionstyle="arc3,rad=-0.42"),
            )
            ax.text(x + box_w / 2, box_y + box_h + 0.62, "+ skip (x)", ha="center", va="center", fontsize=7.8, color="#C05621", fontweight="bold")

    ax.text(
        7.6,
        3.92,
        f"SmallResNet64 — 18-Layer Residual Network Adapted to 64×64 RGB (Random Init, {total_params:,} Trainable Params)",
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color="#111827",
    )
    ax.text(
        7.6,
        0.42,
        "1 Stem Conv3×3 + 4 Stages × (2 Residual Blocks × 2 Conv3×3) + 1 Linear Head = 18 weighted layers  |  1×1 Conv skip projection when stride = 2",
        ha="center",
        va="center",
        fontsize=8.5,
        color="#475569",
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_resnet_trial_curves(
    save_path: Path,
    trial_histories: list[dict[str, Any]],
    best_run_id: str,
) -> None:
    """Plot Train Loss and VAL Macro-F1 training curves across all 4 SmallResNet64 trials."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=180)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    for idx, entry in enumerate(trial_histories):
        hist = entry["history"]
        steps = [h["step"] for h in hist]
        tr_loss = [h["train_loss"] for h in hist]
        val_f1 = [h["val_macro_f1"] for h in hist]
        is_best = entry["run_id"] == best_run_id
        lw = 2.6 if is_best else 1.5
        alpha = 1.0 if is_best else 0.72
        star = " [BEST]" if is_best else ""
        label = f"T{entry['trial_id']}: {entry['label']} (VAL F1={entry['val_macro_f1']:.4f}){star}"

        axes[0].plot(steps, tr_loss, color=colors[idx % len(colors)], lw=lw, alpha=alpha, label=label)
        axes[1].plot(steps, val_f1, color=colors[idx % len(colors)], lw=lw, alpha=alpha, label=label)

    axes[0].set_title("SmallResNet64 — Training Cross-Entropy Loss (4 Trials)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Training Steps (mini-batch updates)")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=7.8, loc="upper right")

    axes[1].set_title("SmallResNet64 — VAL Macro-F1 Across 4 Trials", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Training Steps (mini-batch updates)")
    axes[1].set_ylabel("VAL Macro-F1")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=7.8, loc="lower right")

    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_resnet_study(
    config_path: Path,
    npz_path: Path,
    ckpt_dir: Path | None = None,
    runs_dir: Path | None = None,
    tables_dir: Path | None = None,
    figures_dir: Path | None = None,
    checkpoints_csv: Path | None = None,
    register_best: bool = True,
) -> dict[str, Any]:
    """Run all <=4 SmallResNet64 trials on VAL, then evaluate ONLY the winner ONCE on TEST."""
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    trials = cfg["trials"]
    if len(trials) > 4:
        raise ValueError(f"Milestone 2 Slide 14 allows at most 4 trials per classifier; got {len(trials)}.")

    c_dir = ckpt_dir if ckpt_dir is not None else (PROJECT_ROOT / "checkpoints")
    r_dir = runs_dir if runs_dir is not None else (PROJECT_ROOT / "results" / "runs")
    t_dir = tables_dir if tables_dir is not None else (PROJECT_ROOT / "results" / "tables")
    f_dir = figures_dir if figures_dir is not None else (PROJECT_ROOT / "results" / "figures")
    t_dir.mkdir(parents=True, exist_ok=True)
    f_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    mean, std = load_train_channel_stats(npz_path)
    train_tf, eval_tf = build_fair_image_transforms(mean, std)

    train_ds = NPZImageDataset(npz_path, split="train", transform=train_tf)
    val_ds = NPZImageDataset(npz_path, split="val", transform=eval_tf)
    test_ds = NPZImageDataset(npz_path, split="test", transform=eval_tf)

    batch_size = int(cfg.get("batch_size", SHARED_BATCH_SIZE))
    max_steps = int(cfg.get("max_steps", SHARED_MAX_STEPS))
    eval_every = int(cfg.get("eval_every_steps", SHARED_EVAL_EVERY_STEPS))
    patience = int(cfg.get("patience_evals", SHARED_PATIENCE_EVALS))
    seed = int(cfg.get("seed", 42))
    channels = tuple(int(c) for c in cfg.get("channels", [32, 64, 128, 256]))
    blocks = tuple(int(b) for b in cfg.get("blocks_per_stage", [2, 2, 2, 2]))
    num_classes = int(cfg.get("num_classes", 10))
    member = str(cfg.get("member", "Omar"))

    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    trial_rows: list[dict[str, Any]] = []
    trial_histories: list[dict[str, Any]] = []
    best_trial_result: dict[str, Any] | None = None
    best_trial_cfg: dict[str, Any] | None = None
    best_val_f1 = -1.0

    for trial in trials:
        run_id = str(trial["run_id"])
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

        model = SmallResNet64(
            num_classes=num_classes,
            channels=channels,
            blocks_per_stage=blocks,
            dropout=float(trial.get("dropout", 0.0)),
        )
        optimizer, scheduler = build_trial_optimizer_and_scheduler(model, trial, max_steps=max_steps)

        full_cfg = {
            "architecture": "SmallResNet64",
            "num_classes": num_classes,
            "channels": list(channels),
            "blocks_per_stage": list(blocks),
            "batch_size": batch_size,
            "max_steps": max_steps,
            "eval_every_steps": eval_every,
            "patience_evals": patience,
            "seed": seed,
            **trial,
        }

        trainer = StepTrainer(
            trainer_cfg=StepTrainerConfig(
                run_id=run_id,
                member=member,
                milestone="M2",
                model_name=f"SmallResNet64(drop={trial.get('dropout', 0.0)})",
                seed=seed,
                max_steps=max_steps,
                eval_every_steps=eval_every,
                patience_evals=patience,
            ),
            full_config_dict=full_cfg,
            ckpt_dir=c_dir,
            runs_dir=r_dir,
            checkpoints_csv=checkpoints_csv,
            register_ckpt=False,  # Register only the single winning checkpoint in checkpoints.csv
            cloud_url=TEAM_DRIVE_URL,
        )

        print(f"\n[SmallResNet64] Starting {run_id}: {trial['note']} ...")
        # ZERO TEST LEAKAGE: test_loader=None during all 4 hyperparameter trials!
        res = trainer.fit(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            test_loader=None,
            device=device,
        )
        m = res["metrics"]
        print(
            f"  -> {run_id} done in {res['training_time_sec']:.1f}s | "
            f"VAL Acc={m['val_top1_acc']*100:.2f}% | VAL F1={m['val_macro_f1']:.4f} | "
            f"best_step={m['best_step']} | VRAM={res['peak_gpu_memory_mb']:.1f} MB"
        )

        label_str = f"{trial['optimizer']} lr={trial['lr']} wd={trial.get('weight_decay', 0)}"
        trial_histories.append(
            {
                "trial_id": trial["trial_id"],
                "run_id": run_id,
                "label": label_str,
                "val_macro_f1": m["val_macro_f1"],
                "history": res["history"],
            }
        )
        trial_rows.append(
            {
                "trial_id": trial["trial_id"],
                "run_id": run_id,
                "optimizer": trial["optimizer"],
                "lr": trial["lr"],
                "weight_decay": trial.get("weight_decay", 0.0),
                "momentum": trial.get("momentum", ""),
                "dropout": trial.get("dropout", 0.0),
                "scheduler": trial.get("scheduler", "cosine"),
                "best_step": m["best_step"],
                "steps_completed": m["steps_completed"],
                "val_top1_acc": m["val_top1_acc"],
                "val_macro_f1": m["val_macro_f1"],
                "test_top1_acc": "",
                "test_macro_f1": "",
                "params_total": m["params"]["total"],
                "training_time_sec": res["training_time_sec"],
                "inference_ms_per_img": m["inference_ms_per_img"],
                "peak_gpu_memory_mb": res["peak_gpu_memory_mb"],
                "selected": False,
            }
        )

        if m["val_macro_f1"] > best_val_f1:
            best_val_f1 = float(m["val_macro_f1"])
            best_trial_result = res
            best_trial_cfg = full_cfg

    assert best_trial_result is not None and best_trial_cfg is not None
    winner_run_id = best_trial_result["run_id"]
    winner_model: SmallResNet64 = best_trial_result["model"]

    # Evaluate ONLY the winning trial ONCE on the sealed TEST split
    final_val = evaluate_image_classifier(winner_model, val_loader, device=device)
    final_test = evaluate_image_classifier(winner_model, test_loader, device=device)
    print(
        f"\n[SmallResNet64] WINNER by VAL Macro-F1: {winner_run_id}\n"
        f"  VAL  Top-1 Acc = {final_val['top1_acc']*100:.2f}% | Macro-F1 = {final_val['macro_f1']:.4f}\n"
        f"  TEST Top-1 Acc = {final_test['top1_acc']*100:.2f}% | Macro-F1 = {final_test['macro_f1']:.4f}\n"
        f"  Inference = {final_test['inference_ms_per_img']:.4f} ms/img | Params = {count_parameters(winner_model)['total']:,}"
    )

    # Copy winning trial checkpoint to canonical filename `m2_resnet_100pct_best.pt`
    canonical_run_id = "m2_resnet_100pct_best"
    canonical_ckpt = c_dir / f"{canonical_run_id}.pt"
    shutil.copy2(best_trial_result["checkpoint_path"], canonical_ckpt)

    sha256_hash = None
    if register_best:
        sha256_hash = register_checkpoint(
            checkpoint_path=canonical_ckpt,
            checkpoint_id=f"ckpt_{canonical_run_id}",
            run_id=canonical_run_id,
            member=member,
            milestone="M2",
            model_name=f"SmallResNet64(drop={best_trial_cfg.get('dropout', 0.0)})",
            val_metric_name="val_macro_f1",
            val_metric_value=final_val["macro_f1"],
            cloud_url=TEAM_DRIVE_URL,
            csv_path=checkpoints_csv,
        )

    # Write canonical best run record (with TEST evaluated once)
    best_metrics = {
        "winning_trial_run_id": winner_run_id,
        "best_step": best_trial_result["metrics"]["best_step"],
        "steps_completed": best_trial_result["metrics"]["steps_completed"],
        "val_top1_acc": final_val["top1_acc"],
        "val_macro_f1": final_val["macro_f1"],
        "val_loss": final_val["loss"],
        "test_top1_acc": final_test["top1_acc"],
        "test_macro_f1": final_test["macro_f1"],
        "test_loss": final_test["loss"],
        "inference_ms_per_img": final_test["inference_ms_per_img"],
        "params": count_parameters(winner_model),
    }
    save_run_record(
        run_id=canonical_run_id,
        member=member,
        config=best_trial_cfg,
        metrics=best_metrics,
        session_time_sec=best_trial_result["training_time_sec"],
        peak_gpu_memory_mb=best_trial_result["peak_gpu_memory_mb"],
        status="completed",
        extra={
            "checkpoint": f"checkpoints/{canonical_ckpt.name}",
            "checkpoint_sha256": sha256_hash,
            "history": best_trial_result["history"],
        },
        runs_dir=r_dir,
    )

    # Mark winner row and record TEST metrics in trials CSV
    for row in trial_rows:
        if row["run_id"] == winner_run_id:
            row["selected"] = True
            row["test_top1_acc"] = final_test["top1_acc"]
            row["test_macro_f1"] = final_test["macro_f1"]
            row["inference_ms_per_img"] = final_test["inference_ms_per_img"]

    trials_csv = t_dir / "m2_resnet_trials.csv"
    with open(trials_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(trial_rows[0].keys()))
        writer.writeheader()
        writer.writerows(trial_rows)

    # Generate architecture block diagram & 4-trial curves
    plot_resnet_architecture_diagram(f_dir / "fig_m2_resnet_architecture.png", winner_model)
    plot_resnet_trial_curves(f_dir / "fig_m2_resnet_curves.png", trial_histories, best_run_id=winner_run_id)

    return {
        "winner_run_id": winner_run_id,
        "canonical_ckpt": str(canonical_ckpt),
        "checkpoint_sha256": sha256_hash,
        "metrics": best_metrics,
        "trials_csv": str(trials_csv),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Milestone 2 Step 1: SmallResNet64 4-Trial Study (Omar)")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "m2_resnet.json")
    parser.add_argument("--npz", type=Path, default=PROJECT_ROOT / "data" / "imagenet10_64x64.npz")
    args = parser.parse_args()
    run_resnet_study(config_path=args.config, npz_path=args.npz)


if __name__ == "__main__":
    main()
