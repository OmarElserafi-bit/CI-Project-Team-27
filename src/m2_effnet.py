"""
Milestone 2 — Step 1, Classifier 2 (Moaz Elhawwary, Team T27):
From-Scratch 64x64 Efficient Inverted-Residual Network (`SmallEfficientNet64`) + 4-Trial Controlled Study.

Architecture (MBConv / depthwise-separable inverted residual blocks adapted to 64x64 RGB):
  Stem   : Conv 3x3 (3 -> 32, stride 1) + BN + ReLU6                   -> 32 x 64 x 64
  Stage 1: 1x MBConv (32 -> 24, stride 1, expand 1)                    -> 24 x 64 x 64
  Stage 2: 2x MBConv (24 -> 24, stride 2 on block 1, expand 6)         -> 24 x 32 x 32
  Stage 3: 3x MBConv (24 -> 48, stride 2 on block 1, expand 6)         -> 48 x 16 x 16
  Stage 4: 2x MBConv (48 -> 96, stride 1, expand 6)                    -> 96 x 16 x 16
  Stage 5: 2x MBConv (96 -> 160, stride 2 on block 1, expand 6)        -> 160 x 8 x 8
  Head   : Conv 1x1 (160 -> 320) + BN + ReLU6 -> GlobalAvgPool -> Dropout -> Linear(320, 10)
  Total trainable parameters: ~0.79M (100% random initialization; zero pretrained weights).

Protocol (identical to Milestone 1 & SmallResNet64):
  - Fixed budget: max_steps = 2730 (steps, NOT epochs), batch_size = 128
  - Identical augmentation: RandomHorizontalFlip + RandomCrop(64, pad=4) + TRAIN-only norm
  - Identical early stopping on VAL Macro-F1 (eval_every = 91 steps, patience = 8)
  - At most 4 hyperparameter trials at 100% labels; ALL 4 trials logged to results/runs/
  - TEST evaluated ONCE on the single winning trial selected strictly by VAL Macro-F1.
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


DEFAULT_STAGE_SPECS: tuple[tuple[int, int, int, int], ...] = (
    # (out_channels, num_blocks, first_stride, expand_ratio)
    (24, 1, 1, 1),   # Stage 1: 64x64
    (24, 2, 2, 6),   # Stage 2: 32x32 (block 2 is 32x32x24 -> 144 -> 24 + skip)
    (48, 3, 2, 6),   # Stage 3: 16x16
    (96, 2, 1, 6),   # Stage 4: 16x16
    (160, 2, 2, 6),  # Stage 5: 8x8
)


class MBConvBlock(nn.Module):
    """
    Inverted-residual MobileNetV2 / EfficientNet block (MBConv):
      1. Expand  (if expand_ratio > 1): 1x1 Conv (in_ch -> mid_ch) + BN + ReLU6
      2. Depthwise                    : 3x3 Conv (mid_ch -> mid_ch, groups=mid_ch, stride) + BN + ReLU6
      3. Project (linear bottleneck)  : 1x1 Conv (mid_ch -> out_ch) + BN (no ReLU!)
      4. Skip connection              : x + block(x) when stride == 1 and in_ch == out_ch.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        expand_ratio: int = 6,
    ):
        super().__init__()
        if stride not in {1, 2}:
            raise ValueError(f"MBConvBlock stride must be 1 or 2; got {stride}.")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.expand_ratio = expand_ratio
        mid_channels = in_channels * expand_ratio
        self.mid_channels = mid_channels
        self.use_res_connect = (stride == 1) and (in_channels == out_channels)

        layers: list[nn.Module] = []
        if expand_ratio != 1:
            layers.extend(
                [
                    nn.Conv2d(in_channels, mid_channels, kernel_size=1, stride=1, padding=0, bias=False),
                    nn.BatchNorm2d(mid_channels),
                    nn.ReLU6(inplace=True),
                ]
            )
        layers.extend(
            [
                # Depthwise 3x3 spatial filtering: one 3x3 filter per channel (no cross-channel sum)
                nn.Conv2d(
                    mid_channels,
                    mid_channels,
                    kernel_size=3,
                    stride=stride,
                    padding=1,
                    groups=mid_channels,
                    bias=False,
                ),
                nn.BatchNorm2d(mid_channels),
                nn.ReLU6(inplace=True),
                # Pointwise 1x1 linear projection back to narrow bottleneck (no activation)
                nn.Conv2d(mid_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_channels),
            ]
        )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if self.use_res_connect:
            return x + out
        return out


class SmallEfficientNet64(nn.Module):
    """
    Compact Efficient Network (MBConv inverted-residual CNN) adapted to 64x64 RGB images.
    Uses a stride-1 3x3 stem to preserve spatial detail on 64x64 inputs and achieves
    ~3.5x parameter savings over a standard 3x3 ResNet (~0.79M vs ~2.80M parameters).
    """

    def __init__(
        self,
        num_classes: int = 10,
        stem_channels: int = 32,
        head_channels: int = 320,
        stage_specs: tuple[tuple[int, int, int, int], ...] | list[list[int]] = DEFAULT_STAGE_SPECS,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.stem_channels = int(stem_channels)
        self.head_channels = int(head_channels)
        self.stage_specs = tuple((int(c), int(n), int(s), int(e)) for c, n, s, e in stage_specs)
        self.dropout_p = float(dropout)

        self.stem = nn.Sequential(
            nn.Conv2d(3, self.stem_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(self.stem_channels),
            nn.ReLU6(inplace=True),
        )

        self.stages = nn.ModuleList()
        in_ch = self.stem_channels
        for out_ch, num_blocks, first_stride, expand_ratio in self.stage_specs:
            blocks: list[nn.Module] = []
            for i in range(num_blocks):
                s = first_stride if i == 0 else 1
                blocks.append(MBConvBlock(in_ch, out_ch, stride=s, expand_ratio=expand_ratio))
                in_ch = out_ch
            self.stages.append(nn.Sequential(*blocks))

        self.head_conv = nn.Sequential(
            nn.Conv2d(in_ch, self.head_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(self.head_channels),
            nn.ReLU6(inplace=True),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=self.dropout_p) if self.dropout_p > 0 else nn.Identity()
        self.fc = nn.Linear(self.head_channels, self.num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        """He / Kaiming random initialization from scratch (zero pretrained weights)."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        x = self.head_conv(x)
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


def plot_effnet_architecture_diagram(save_path: Path, model: SmallEfficientNet64) -> None:
    """Draw a clean block diagram of SmallEfficientNet64 showing tensor shapes & parameter counts."""
    save_path.parent.mkdir(parents=True, exist_ok=True)

    spatial_sizes = [64, 64, 32, 16, 16, 8]
    stage_boxes: list[tuple[str, str, str, str, str, bool]] = [
        ("Input\nImage", "3 × 64 × 64", "0", "#EEF2F7", "#4A607A", False),
        (
            "Stem\nConv 3×3 (s=1)\n+ BN + ReLU6",
            f"{model.stem_channels} × 64 × 64",
            f"{count_parameters(model.stem)['total']:,}",
            "#E0F2FE",
            "#0369A1",
            False,
        ),
    ]

    for idx, ((out_c, n_blk, s, exp), sp) in enumerate(zip(model.stage_specs, spatial_sizes[1:]), start=1):
        p_cnt = count_parameters(model.stages[idx - 1])["total"]
        has_skip = n_blk > 1 or (s == 1 and idx > 1)
        stage_boxes.append(
            (
                f"Stage {idx}\n{n_blk}× MBConv{exp} (s={s})",
                f"{out_c} × {sp} × {sp}",
                f"{p_cnt:,}",
                "#DCFCE7" if exp > 1 else "#ECFCCB",
                "#15803D",
                has_skip,
            )
        )

    head_params = count_parameters(model.head_conv)["total"] + count_parameters(model.fc)["total"]
    stage_boxes.append(
        (
            "1×1 Conv + GAP\n+ Dropout + FC",
            f"{model.head_channels} → {model.num_classes} logits",
            f"{head_params:,}",
            "#FEF3C7",
            "#B45309",
            False,
        )
    )

    total_params = count_parameters(model)["total"]
    fig, ax = plt.subplots(figsize=(16.0, 4.3), dpi=180)
    ax.set_xlim(0, 16.8)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    x_positions = [0.18 + i * 2.06 for i in range(len(stage_boxes))]
    box_w, box_h, box_y = 1.74, 1.92, 1.22

    for i, (title, shape_txt, p_txt, facecolor, edgecolor, has_skip) in enumerate(stage_boxes):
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
        ax.text(
            x + box_w / 2,
            box_y + 1.36,
            title,
            ha="center",
            va="center",
            fontsize=8.1,
            fontweight="bold",
            color="#1A2433",
        )
        ax.text(
            x + box_w / 2,
            box_y + 0.64,
            shape_txt,
            ha="center",
            va="center",
            fontsize=8.0,
            color="#2D3B4E",
            family="monospace",
        )
        ax.text(
            x + box_w / 2,
            box_y + 0.23,
            f"params: {p_txt}",
            ha="center",
            va="center",
            fontsize=7.4,
            color="#556270",
        )

        if i < len(stage_boxes) - 1:
            ax.annotate(
                "",
                xy=(x_positions[i + 1] - 0.04, box_y + box_h / 2),
                xytext=(x + box_w + 0.04, box_y + box_h / 2),
                arrowprops=dict(arrowstyle="->", color="#334155", lw=1.6),
            )

        if has_skip:
            ax.annotate(
                "",
                xy=(x + box_w - 0.14, box_y + box_h + 0.08),
                xytext=(x + 0.14, box_y + box_h + 0.08),
                arrowprops=dict(arrowstyle="->", color="#15803D", lw=1.4, connectionstyle="arc3,rad=-0.40"),
            )
            ax.text(
                x + box_w / 2,
                box_y + box_h + 0.58,
                "+ skip (s=1)",
                ha="center",
                va="center",
                fontsize=7.4,
                color="#15803D",
                fontweight="bold",
            )

    ax.text(
        8.4,
        4.08,
        f"SmallEfficientNet64 — Inverted-Residual MBConv Network Adapted to 64×64 RGB (Random Init, {total_params:,} Trainable Params)",
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color="#111827",
    )
    ax.text(
        8.4,
        0.46,
        "Inside each MBConv6 block: (1) 1×1 Expand (C → 6C) + BN + ReLU6  →  (2) 3×3 Depthwise (groups=6C) + BN + ReLU6  →  (3) 1×1 Linear Project (6C → C_out) + BN (no ReLU) + Residual Skip",
        ha="center",
        va="center",
        fontsize=8.3,
        color="#334155",
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_effnet_trial_curves(
    save_path: Path,
    trial_histories: list[dict[str, Any]],
    best_run_id: str,
) -> None:
    """Plot Train Cross-Entropy Loss and VAL Macro-F1 curves across all 4 SmallEfficientNet64 trials."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=180)
    colors = ["#0284c7", "#16a34a", "#d97706", "#dc2626"]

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

    axes[0].set_title("SmallEfficientNet64 — Training Cross-Entropy Loss (4 Trials)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Training Steps (mini-batch updates)")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=7.8, loc="upper right")

    axes[1].set_title("SmallEfficientNet64 — VAL Macro-F1 Across 4 Trials", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Training Steps (mini-batch updates)")
    axes[1].set_ylabel("VAL Macro-F1")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=7.8, loc="lower right")

    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_effnet_study(
    config_path: Path,
    npz_path: Path,
    ckpt_dir: Path | None = None,
    runs_dir: Path | None = None,
    tables_dir: Path | None = None,
    figures_dir: Path | None = None,
    checkpoints_csv: Path | None = None,
    register_best: bool = True,
) -> dict[str, Any]:
    """Run all <=4 SmallEfficientNet64 trials on VAL, then evaluate ONLY the winner ONCE on TEST."""
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    trials = cfg["trials"]
    if len(trials) > 4:
        raise ValueError(f"Milestone 2 protocol allows at most 4 trials per classifier; got {len(trials)}.")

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
    stem_ch = int(cfg.get("stem_channels", 32))
    head_ch = int(cfg.get("head_channels", 320))
    stage_specs = tuple((int(c), int(n), int(s), int(e)) for c, n, s, e in cfg.get("stage_specs", DEFAULT_STAGE_SPECS))
    num_classes = int(cfg.get("num_classes", 10))
    member = str(cfg.get("member", "Moaz"))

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

        model = SmallEfficientNet64(
            num_classes=num_classes,
            stem_channels=stem_ch,
            head_channels=head_ch,
            stage_specs=stage_specs,
            dropout=float(trial.get("dropout", 0.1)),
        )
        optimizer, scheduler = build_trial_optimizer_and_scheduler(model, trial, max_steps=max_steps)

        full_cfg = {
            "architecture": "SmallEfficientNet64",
            "num_classes": num_classes,
            "stem_channels": stem_ch,
            "head_channels": head_ch,
            "stage_specs": [list(s) for s in stage_specs],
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
                model_name=f"SmallEfficientNet64(drop={trial.get('dropout', 0.1)})",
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

        print(f"\n[SmallEfficientNet64] Starting {run_id}: {trial['note']} ...")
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
                "dropout": trial.get("dropout", 0.1),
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
    winner_model: SmallEfficientNet64 = best_trial_result["model"]

    # Evaluate ONLY the winning trial ONCE on the sealed TEST split
    final_val = evaluate_image_classifier(winner_model, val_loader, device=device)
    final_test = evaluate_image_classifier(winner_model, test_loader, device=device)
    print(
        f"\n[SmallEfficientNet64] WINNER by VAL Macro-F1: {winner_run_id}\n"
        f"  VAL  Top-1 Acc = {final_val['top1_acc']*100:.2f}% | Macro-F1 = {final_val['macro_f1']:.4f}\n"
        f"  TEST Top-1 Acc = {final_test['top1_acc']*100:.2f}% | Macro-F1 = {final_test['macro_f1']:.4f}\n"
        f"  Inference = {final_test['inference_ms_per_img']:.4f} ms/img | Params = {count_parameters(winner_model)['total']:,}"
    )

    # Copy winning trial checkpoint to canonical filename `m2_effnet_100pct_best.pt`
    canonical_run_id = "m2_effnet_100pct_best"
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
            model_name=f"SmallEfficientNet64(drop={best_trial_cfg.get('dropout', 0.1)})",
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

    for row in trial_rows:
        if row["run_id"] == winner_run_id:
            row["selected"] = True
            row["test_top1_acc"] = final_test["top1_acc"]
            row["test_macro_f1"] = final_test["macro_f1"]
            row["inference_ms_per_img"] = final_test["inference_ms_per_img"]

    trials_csv = t_dir / "m2_effnet_trials.csv"
    with open(trials_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(trial_rows[0].keys()))
        writer.writeheader()
        writer.writerows(trial_rows)

    plot_effnet_architecture_diagram(f_dir / "fig_m2_effnet_architecture.png", winner_model)
    plot_effnet_trial_curves(f_dir / "fig_m2_effnet_curves.png", trial_histories, best_run_id=winner_run_id)

    return {
        "winner_run_id": winner_run_id,
        "canonical_ckpt": str(canonical_ckpt),
        "checkpoint_sha256": sha256_hash,
        "metrics": best_metrics,
        "trials_csv": str(trials_csv),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Milestone 2 Step 1: SmallEfficientNet64 4-Trial Study (Moaz)")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "m2_effnet.json")
    parser.add_argument("--npz", type=Path, default=PROJECT_ROOT / "data" / "imagenet10_64x64.npz")
    args = parser.parse_args()
    run_effnet_study(config_path=args.config, npz_path=args.npz)


if __name__ == "__main__":
    main()
