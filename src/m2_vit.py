"""
Milestone 2 — Step 1, Classifier 3 (Youssef Khayrat, Team T27):
From-Scratch 64x64 Vision Transformer (`SmallViT64`) + 4-Trial Controlled Study.

Architecture adapted to 64x64 RGB (100% random initialization; zero pretrained weights):
  - Patch Embedding : Conv2d(3 -> 192, kernel=8, stride=8) -> 64 patch tokens (8x8 grid)
  - Token Sequence  : Prepend learnable [CLS] token + add learnable 1D positional embedding -> (65, 192)
  - Encoder         : 6 Pre-Norm Transformer blocks (3-head MHSA, head_dim=64, MLP 192->768->192, GELU)
  - Classification  : Final LayerNorm -> [CLS] token -> Linear(192, 10) -> 10 logits
  Total trainable parameters: ~2.72M.

Fair Comparison Protocol (identical to Milestone 1):
  - Fixed budget: max_steps = 2730, batch_size = 128
  - Identical augmentation: RandomHorizontalFlip + RandomCrop(64, pad=4) + TRAIN-only stats
  - Identical early stopping on VAL Macro-F1 (eval_every = 91 steps, patience = 8)
  - At most 4 hyperparameter trials at 100% labels; all 4 trials logged to results/runs/
  - Sealed TEST split evaluated ONCE on the single winning trial selected by VAL Macro-F1.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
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


class PatchEmbedding(nn.Module):
    """Split a 64x64 RGB image into non-overlapping patch_size x patch_size tokens."""

    def __init__(
        self,
        img_size: int = 64,
        patch_size: int = 8,
        in_channels: int = 3,
        embed_dim: int = 192,
    ):
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError(f"img_size ({img_size}) must be divisible by patch_size ({patch_size}).")
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, 3, 64, 64) -> (B, embed_dim, 8, 8) -> (B, 64, embed_dim)
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class MultiHeadSelfAttention(nn.Module):
    """Standard scaled dot-product multi-head self-attention."""

    def __init__(
        self,
        embed_dim: int = 192,
        num_heads: int = 3,
        attn_dropout: float = 0.0,
        proj_dropout: float = 0.1,
    ):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads}).")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=True)
        self.attn_drop = nn.Dropout(attn_dropout)
        self.proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.proj_drop = nn.Dropout(proj_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        qkv = self.qkv(x).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, N, Dh)
        q, k, v = qkv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).reshape(bsz, seq_len, dim)
        out = self.proj_drop(self.proj(out))
        return out


class TransformerEncoderBlock(nn.Module):
    """Pre-Norm Transformer encoder block: LN -> MHSA -> Add, LN -> MLP -> Add."""

    def __init__(
        self,
        embed_dim: int = 192,
        num_heads: int = 3,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        attn_dropout: float = 0.0,
    ):
        super().__init__()
        hidden_dim = int(embed_dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            attn_dropout=attn_dropout,
            proj_dropout=dropout,
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class SmallViT64(nn.Module):
    """
    Compact Vision Transformer adapted for 64x64 RGB images trained from scratch.
    Default configuration: 8x8 patches (64 tokens + [CLS]), 6 encoder blocks,
    embed_dim=192, 3 attention heads, mlp_ratio=4.0 (~2.72M trainable parameters).
    """

    def __init__(
        self,
        img_size: int = 64,
        patch_size: int = 8,
        in_channels: int = 3,
        num_classes: int = 10,
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 3,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        attn_dropout: float = 0.0,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.mlp_ratio = float(mlp_ratio)
        self.dropout_p = float(dropout)
        self.attn_dropout_p = float(attn_dropout)

        self.patch_embed = PatchEmbedding(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim,
        )
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=self.dropout_p)

        self.blocks = nn.ModuleList(
            [
                TransformerEncoderBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=self.dropout_p,
                    attn_dropout=self.attn_dropout_p,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        """Truncated-normal random initialization from scratch (zero pretrained weights)."""
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz = x.shape[0]
        tokens = self.patch_embed(x)  # (B, 64, 192)
        cls_tokens = self.cls_token.expand(bsz, -1, -1)  # (B, 1, 192)
        x = torch.cat((cls_tokens, tokens), dim=1)  # (B, 65, 192)
        x = self.pos_drop(x + self.pos_embed)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        cls_out = x[:, 0]
        return self.head(cls_out)


def build_vit_optimizer_and_scheduler(
    model: nn.Module,
    trial_cfg: dict[str, Any],
    max_steps: int,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler | None]:
    """Construct optimizer and step-level LR schedule for a SmallViT64 trial."""
    opt_name = str(trial_cfg.get("optimizer", "adamw")).lower()
    lr = float(trial_cfg["lr"])
    wd = float(trial_cfg.get("weight_decay", 0.05))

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

    sched_name = str(trial_cfg.get("scheduler", "warmup_cosine")).lower()
    if sched_name == "warmup_cosine":
        warmup_steps = int(trial_cfg.get("warmup_steps", 200))
        min_lr_ratio = float(trial_cfg.get("min_lr_ratio", 0.01))

        def lr_lambda(step: int) -> float:
            if warmup_steps > 0 and step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
            progress = min(max(progress, 0.0), 1.0)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

        scheduler: torch.optim.lr_scheduler.LRScheduler | None = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=lr_lambda
        )
    elif sched_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_steps)
    elif sched_name in {"none", ""}:
        scheduler = None
    else:
        raise ValueError(f"Unsupported scheduler: {sched_name!r}")
    return optimizer, scheduler


def plot_vit_architecture_diagram(save_path: Path, model: SmallViT64) -> None:
    """Draw a clean block diagram of SmallViT64 showing token shapes and parameter counts."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    n_patches = model.patch_embed.num_patches
    d = model.embed_dim
    h = model.num_heads
    mlp_h = int(d * model.mlp_ratio)
    depth = model.depth

    patch_params = count_parameters(model.patch_embed)["total"]
    token_params = model.cls_token.numel() + model.pos_embed.numel()
    one_block_params = count_parameters(model.blocks[0])["total"]
    all_blocks_params = count_parameters(model.blocks)["total"]
    head_params = count_parameters(model.norm)["total"] + count_parameters(model.head)["total"]
    total_params = count_parameters(model)["total"]

    stages = [
        ("Input\nImage", f"3 × {model.img_size} × {model.img_size}", "0", "#EEF2F7", "#4A607A"),
        (
            f"Patch Embed\nConv {model.patch_size}×{model.patch_size} (s={model.patch_size})",
            f"{n_patches} × {d}",
            f"{patch_params:,}",
            "#DCEBFA",
            "#1F5A99",
        ),
        (
            "Prepend [CLS]\n+ PosEmbed + Drop",
            f"{n_patches + 1} × {d}",
            f"{token_params:,}",
            "#D3E6F8",
            "#1F5A99",
        ),
        (
            f"{depth}× Encoder Block\nLN → {h}h MHSA → Add\nLN → MLP({mlp_h}) → Add",
            f"{n_patches + 1} × {d}",
            f"{all_blocks_params:,}\n({one_block_params:,}/blk)",
            "#C2DCF5",
            "#15467A",
        ),
        (
            "Final LayerNorm\n+ [CLS] Token",
            f"{d}",
            f"{count_parameters(model.norm)['total']:,}",
            "#E6F4EA",
            "#1E7E34",
        ),
        (
            "Linear Head\nClassifier",
            f"{d} → {model.num_classes} logits",
            f"{count_parameters(model.head)['total']:,}",
            "#FCE5D2",
            "#B84A0C",
        ),
    ]

    fig, ax = plt.subplots(figsize=(14.8, 4.3), dpi=180)
    ax.set_xlim(0, 15.6)
    ax.set_ylim(0, 4.5)
    ax.axis("off")

    x_positions = [0.25 + i * 2.52 for i in range(len(stages))]
    box_w, box_h, box_y = 2.15, 2.05, 1.15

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
        ax.text(
            x + box_w / 2,
            box_y + 1.48,
            title,
            ha="center",
            va="center",
            fontsize=8.4,
            fontweight="bold",
            color="#1A2433",
        )
        ax.text(
            x + box_w / 2,
            box_y + 0.72,
            shape_txt,
            ha="center",
            va="center",
            fontsize=8.3,
            color="#2D3B4E",
            family="monospace",
        )
        ax.text(
            x + box_w / 2,
            box_y + 0.25,
            f"params: {p_txt}",
            ha="center",
            va="center",
            fontsize=7.3,
            color="#556270",
        )

        if i < len(stages) - 1:
            ax.annotate(
                "",
                xy=(x_positions[i + 1] - 0.05, box_y + box_h / 2),
                xytext=(x + box_w + 0.05, box_y + box_h / 2),
                arrowprops=dict(arrowstyle="->", color="#334155", lw=1.6),
            )

        # Residual skip arc over the Transformer Encoder stack
        if i == 3:
            ax.annotate(
                "",
                xy=(x + box_w - 0.14, box_y + box_h + 0.08),
                xytext=(x + 0.14, box_y + box_h + 0.08),
                arrowprops=dict(arrowstyle="->", color="#C05621", lw=1.6, connectionstyle="arc3,rad=-0.38"),
            )
            ax.text(
                x + box_w / 2,
                box_y + box_h + 0.65,
                "+ residual skips (MHSA & MLP)",
                ha="center",
                va="center",
                fontsize=7.9,
                color="#C05621",
                fontweight="bold",
            )

    ax.text(
        7.8,
        4.20,
        f"SmallViT64 — Vision Transformer Adapted to 64×64 RGB (Random Init, {total_params:,} Trainable Params)",
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color="#111827",
    )
    ax.text(
        7.8,
        0.42,
        f"{model.patch_size}×{model.patch_size} Patches ({n_patches} tokens + 1 [CLS])  |  {depth} Pre-Norm Blocks (embed={d}, heads={h}, head_dim={d // h}, MLP={mlp_h}, GELU)  |  Head+LN: {head_params:,} params",
        ha="center",
        va="center",
        fontsize=8.4,
        color="#475569",
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_vit_trial_curves(
    save_path: Path,
    trial_histories: list[dict[str, Any]],
    best_run_id: str,
) -> None:
    """Plot Train Cross-Entropy Loss and VAL Macro-F1 across all SmallViT64 trials."""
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

    axes[0].set_title("SmallViT64 — Training Cross-Entropy Loss (4 Trials)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Training Steps (mini-batch updates)")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=7.6, loc="upper right")

    axes[1].set_title("SmallViT64 — VAL Macro-F1 Across 4 Trials", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Training Steps (mini-batch updates)")
    axes[1].set_ylabel("VAL Macro-F1")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=7.6, loc="lower right")

    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_vit_study(
    config_path: Path,
    npz_path: Path,
    ckpt_dir: Path | None = None,
    runs_dir: Path | None = None,
    tables_dir: Path | None = None,
    figures_dir: Path | None = None,
    checkpoints_csv: Path | None = None,
    register_best: bool = True,
) -> dict[str, Any]:
    """Run all <=4 SmallViT64 trials on VAL, then evaluate ONLY the winner ONCE on TEST."""
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    trials = cfg["trials"]
    if len(trials) > 4:
        raise ValueError(f"At most 4 trials per classifier are permitted; got {len(trials)}.")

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
    num_classes = int(cfg.get("num_classes", 10))
    img_size = int(cfg.get("img_size", 64))
    patch_size = int(cfg.get("patch_size", 8))
    embed_dim = int(cfg.get("embed_dim", 192))
    depth = int(cfg.get("depth", 6))
    num_heads = int(cfg.get("num_heads", 3))
    mlp_ratio = float(cfg.get("mlp_ratio", 4.0))
    member = str(cfg.get("member", "Youssef"))

    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda")
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda")
    )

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

        dropout = float(trial.get("dropout", 0.1))
        attn_dropout = float(trial.get("attn_dropout", 0.0))
        model = SmallViT64(
            img_size=img_size,
            patch_size=patch_size,
            num_classes=num_classes,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            attn_dropout=attn_dropout,
        )
        optimizer, scheduler = build_vit_optimizer_and_scheduler(model, trial, max_steps=max_steps)

        full_cfg = {
            "architecture": "SmallViT64",
            "img_size": img_size,
            "patch_size": patch_size,
            "num_classes": num_classes,
            "embed_dim": embed_dim,
            "depth": depth,
            "num_heads": num_heads,
            "mlp_ratio": mlp_ratio,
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
                model_name=f"SmallViT64(p={patch_size},d={embed_dim},L={depth},drop={dropout})",
                seed=seed,
                max_steps=max_steps,
                eval_every_steps=eval_every,
                patience_evals=patience,
            ),
            full_config_dict=full_cfg,
            ckpt_dir=c_dir,
            runs_dir=r_dir,
            checkpoints_csv=checkpoints_csv,
            register_ckpt=False,
            cloud_url=TEAM_DRIVE_URL,
        )

        print(f"\n[SmallViT64] Starting {run_id}: {trial['note']} ...")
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

        label_str = f"{trial['optimizer']} lr={trial['lr']} wd={trial.get('weight_decay', 0)} drop={dropout}"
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
                "dropout": dropout,
                "attn_dropout": attn_dropout,
                "warmup_steps": trial.get("warmup_steps", 0),
                "scheduler": trial.get("scheduler", "warmup_cosine"),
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
    winner_model: SmallViT64 = best_trial_result["model"]

    # Evaluate ONLY the winning trial ONCE on the sealed TEST split
    final_val = evaluate_image_classifier(winner_model, val_loader, device=device)
    final_test = evaluate_image_classifier(winner_model, test_loader, device=device)
    print(
        f"\n[SmallViT64] WINNER by VAL Macro-F1: {winner_run_id}\n"
        f"  VAL  Top-1 Acc = {final_val['top1_acc']*100:.2f}% | Macro-F1 = {final_val['macro_f1']:.4f}\n"
        f"  TEST Top-1 Acc = {final_test['top1_acc']*100:.2f}% | Macro-F1 = {final_test['macro_f1']:.4f}\n"
        f"  Inference = {final_test['inference_ms_per_img']:.4f} ms/img | Params = {count_parameters(winner_model)['total']:,}"
    )

    canonical_run_id = "m2_vit_100pct_best"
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
            model_name=f"SmallViT64(p={patch_size},d={embed_dim},L={depth},drop={best_trial_cfg.get('dropout', 0.1)})",
            val_metric_name="val_macro_f1",
            val_metric_value=final_val["macro_f1"],
            cloud_url=TEAM_DRIVE_URL,
            csv_path=checkpoints_csv,
        )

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

    trials_csv = t_dir / "m2_vit_trials.csv"
    with open(trials_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(trial_rows[0].keys()))
        writer.writeheader()
        writer.writerows(trial_rows)

    plot_vit_architecture_diagram(f_dir / "fig_m2_vit_architecture.png", winner_model)
    plot_vit_trial_curves(f_dir / "fig_m2_vit_curves.png", trial_histories, best_run_id=winner_run_id)

    return {
        "winner_run_id": winner_run_id,
        "canonical_ckpt": str(canonical_ckpt),
        "checkpoint_sha256": sha256_hash,
        "metrics": best_metrics,
        "trials_csv": str(trials_csv),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Milestone 2 Step 1: SmallViT64 4-Trial Study (Youssef)")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "m2_vit.json")
    parser.add_argument("--npz", type=Path, default=PROJECT_ROOT / "data" / "imagenet10_64x64.npz")
    args = parser.parse_args()
    run_vit_study(config_path=args.config, npz_path=args.npz)


if __name__ == "__main__":
    main()
