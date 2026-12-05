"""
Milestone 1 — Step 4B (Hazem): End-to-End Classifiers (Classifier 2 & Classifier 3).

Implements:
  - Classifier 2 (Fine-Tuned Encoder): starts from the winning Step 2 Autoencoder
    encoder weights (e.g. checkpoints/ae_run3_latent256_best.pt), attaches a brand-new
    randomly-initialised classification head (linear or 1-hidden-layer MLP), and
    fine-tunes both encoder and head end-to-end.
  - Classifier 3 (Supervised Baseline from Random Weights): instantiates the EXACT
    same encoder + head architecture as Classifier 2, but initialises all weights
    from random numbers (no autoencoder weights loaded).
  - Step-based training loop (counts gradient updates, NOT epochs) so 100% TRAIN
    and 10% TRAIN (3 seeds: 42, 123, 999) receive identical gradient-update budgets.
  - Up to 8 hyperparameter trials at 100% labels (reporting every trial), single TEST
    evaluation of the winning trial, and 3-seed Mean +/- SD reporting at 10% labels.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from torchvision import transforms

from src.autoencoder import ConvEncoder
from src.utils import (
    NPZImageDataset,
    PROJECT_ROOT,
    compute_train_channel_stats,
    count_parameters,
    get_device,
    register_checkpoint,
    save_run_record,
    set_seed,
)

DEFAULT_SEEDS = [42, 123, 999]
DEFAULT_TRIALS = [
    {"trial": 1, "lr_encoder": 1e-4, "lr_head": 1e-3, "weight_decay": 1e-4},
    {"trial": 2, "lr_encoder": 3e-4, "lr_head": 1e-3, "weight_decay": 1e-4},
    {"trial": 3, "lr_encoder": 1e-3, "lr_head": 1e-3, "weight_decay": 1e-4},
    {"trial": 4, "lr_encoder": 3e-4, "lr_head": 3e-3, "weight_decay": 1e-4},
    {"trial": 5, "lr_encoder": 1e-4, "lr_head": 3e-4, "weight_decay": 1e-3},
    {"trial": 6, "lr_encoder": 3e-4, "lr_head": 1e-3, "weight_decay": 1e-3},
]


class EncoderClassifier(nn.Module):
    """
    Shared architecture for Classifier 2 (Fine-Tuned Encoder) and Classifier 3
    (Supervised Baseline from Random Weights).
    """

    def __init__(
        self,
        base_encoder: ConvEncoder,
        latent_dim: int = 256,
        head_type: str = "mlp",
        hidden_dim: int = 128,
        dropout: float = 0.2,
        num_classes: int = 10,
        from_scratch: bool = False,
    ):
        super().__init__()
        if head_type not in {"linear", "mlp"}:
            raise ValueError(f"Unsupported head_type={head_type!r}; expected 'linear' or 'mlp'.")

        self.latent_dim = latent_dim
        self.head_type = head_type
        self.from_scratch = from_scratch
        self.encoder = copy.deepcopy(base_encoder)

        if from_scratch:
            # Classifier 3: wipe any pretrained weights and initialise from random numbers
            self.encoder.apply(self._init_weights)

        for p in self.encoder.parameters():
            p.requires_grad = True

        # Brand-new randomly-initialised head (never reuse a pretrained probe head)
        if head_type == "linear":
            self.head: nn.Module = nn.Linear(latent_dim, num_classes)
        else:
            self.head = nn.Sequential(
                nn.Linear(latent_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_classes),
            )
        self.head.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu, _ = self.encoder.encode(x)
        return self.head(mu)


def load_base_encoder_from_checkpoint(
    ckpt_path: Path,
    device: torch.device | str = "cpu",
) -> tuple[ConvEncoder, dict[str, Any]]:
    """Load ConvEncoder weights and config from a Step 2 autoencoder checkpoint."""
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    latent_dim = int(cfg.get("latent_dim", 256))
    channels = tuple(cfg.get("channels", (32, 64, 128)))
    is_vae = bool(cfg.get("is_vae", False))

    encoder = ConvEncoder(latent_dim=latent_dim, channels=channels, is_vae=is_vae)
    state_dict = ckpt["model_state_dict"]
    enc_state = {
        k[len("encoder."):]: v
        for k, v in state_dict.items()
        if k.startswith("encoder.")
    }
    if not enc_state:
        raise KeyError(f"No 'encoder.*' weights found in checkpoint: {ckpt_path}")
    encoder.load_state_dict(enc_state)
    return encoder, cfg


def load_channel_stats(npz_path: Path, stats_path: Path | None = None) -> tuple[list[float], list[float]]:
    """Load TRAIN channel stats from dataset_stats.json or compute from TRAIN only."""
    target = stats_path if stats_path is not None else (PROJECT_ROOT / "data" / "splits" / "dataset_stats.json")
    if target.exists():
        stats = json.loads(target.read_text(encoding="utf-8"))
        if "train_rgb_mean" in stats and "train_rgb_std" in stats:
            return list(stats["train_rgb_mean"]), list(stats["train_rgb_std"])
    return compute_train_channel_stats(npz_path)


def build_transforms(mean: list[float], std: list[float]) -> tuple[transforms.Compose, transforms.Compose]:
    """Return (train_transform, eval_transform) using TRAIN-only normalization stats."""
    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomCrop(64, padding=4, padding_mode="reflect"),
        transforms.Normalize(mean=mean, std=std),
    ])
    eval_tf = transforms.Compose([
        transforms.Normalize(mean=mean, std=std),
    ])
    return train_tf, eval_tf


@torch.no_grad()
def evaluate_classifier(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    """Compute loss, Top-1 Accuracy, and Macro-F1 on a DataLoader."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_samples = 0
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        bs = x.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_targets.append(y.cpu().numpy())

    y_true = np.concatenate(all_targets) if all_targets else np.array([], dtype=np.int64)
    y_pred = np.concatenate(all_preds) if all_preds else np.array([], dtype=np.int64)
    acc = float(accuracy_score(y_true, y_pred)) if len(y_true) > 0 else 0.0
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0)) if len(y_true) > 0 else 0.0
    return {
        "loss": total_loss / max(total_samples, 1),
        "top1_acc": acc,
        "macro_f1": macro_f1,
        "num_samples": int(total_samples),
    }


def train_step_based(
    model: EncoderClassifier,
    train_loader: DataLoader,
    val_loader: DataLoader,
    run_id: str,
    config: dict[str, Any],
    test_loader: DataLoader | None = None,
    ckpt_dir: Path | None = None,
    runs_dir: Path | None = None,
    register_ckpt: bool = True,
    csv_path: Path | None = None,
) -> dict[str, Any]:
    """
    Train EncoderClassifier for a fixed number of gradient-update steps (`max_steps`),
    evaluating on VAL every `eval_every_steps` with early stopping on VAL Macro-F1.
    """
    device = get_device()
    set_seed(int(config.get("seed", 42)))
    model = model.to(device)

    max_steps = int(config.get("max_steps", 2730))
    eval_every_steps = max(1, int(config.get("eval_every_steps", 91)))
    patience = int(config.get("patience", 8))
    lr_encoder = float(config.get("lr_encoder", 3e-4))
    lr_head = float(config.get("lr_head", 1e-3))
    weight_decay = float(config.get("weight_decay", 1e-4))

    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": lr_encoder},
            {"params": model.head.parameters(), "lr": lr_head},
        ],
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(max_steps, 1))
    criterion = nn.CrossEntropyLoss()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_val_f1 = -1.0
    best_val_acc = 0.0
    best_step = 0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    history: list[dict[str, float]] = []

    t0 = time.perf_counter()
    train_iter = iter(train_loader)
    running_loss = 0.0
    running_count = 0

    for step in range(1, max_steps + 1):
        model.train()
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x, y = next(train_iter)

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        scheduler.step()

        bs = x.size(0)
        running_loss += float(loss.item()) * bs
        running_count += bs

        if step % eval_every_steps == 0 or step == max_steps:
            val_metrics = evaluate_classifier(model, val_loader, device)
            train_loss = running_loss / max(running_count, 1)
            running_loss = 0.0
            running_count = 0

            history.append({
                "step": step,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_metrics["loss"], 6),
                "val_top1_acc": round(val_metrics["top1_acc"], 6),
                "val_macro_f1": round(val_metrics["macro_f1"], 6),
            })

            if val_metrics["macro_f1"] > best_val_f1:
                best_val_f1 = val_metrics["macro_f1"]
                best_val_acc = val_metrics["top1_acc"]
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

    elapsed = time.perf_counter() - t0
    peak_mem_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == "cuda"
        else 0.0
    )

    if best_state is not None:
        model.load_state_dict(best_state)

    final_val = evaluate_classifier(model, val_loader, device)
    final_test = evaluate_classifier(model, test_loader, device) if test_loader is not None else None

    target_ckpt_dir = ckpt_dir if ckpt_dir is not None else (PROJECT_ROOT / "checkpoints")
    target_ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = target_ckpt_dir / f"{run_id}_best.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config,
            "best_step": best_step,
            "best_val_macro_f1": best_val_f1,
            "best_val_top1_acc": best_val_acc,
            "history": history,
        },
        best_ckpt_path,
    )

    metrics: dict[str, Any] = {
        "best_step": best_step,
        "steps_completed": history[-1]["step"] if history else 0,
        "val_top1_acc": round(final_val["top1_acc"], 6),
        "val_macro_f1": round(final_val["macro_f1"], 6),
        "val_loss": round(final_val["loss"], 6),
        "params": count_parameters(model),
    }
    if final_test is not None:
        metrics["test_top1_acc"] = round(final_test["top1_acc"], 6)
        metrics["test_macro_f1"] = round(final_test["macro_f1"], 6)
        metrics["test_loss"] = round(final_test["loss"], 6)

    save_run_record(
        run_id=run_id,
        member="Hazem",
        config=config,
        metrics=metrics,
        session_time_sec=elapsed,
        peak_gpu_memory_mb=peak_mem_mb,
        status="completed",
        extra={"history": history, "checkpoint": str(best_ckpt_path)},
        runs_dir=runs_dir,
    )

    if register_ckpt:
        register_checkpoint(
            checkpoint_path=best_ckpt_path,
            checkpoint_id=run_id,
            run_id=run_id,
            member="Hazem",
            milestone="M1",
            model_name=str(config.get("model_name", "EncoderClassifier")),
            val_metric_name="val_macro_f1",
            val_metric_value=final_val["macro_f1"],
            csv_path=csv_path,
        )

    return {
        "run_id": run_id,
        "checkpoint_path": best_ckpt_path,
        "metrics": metrics,
        "history": history,
    }


def run_100pct_trials(
    classifier_tag: str,
    from_scratch: bool,
    npz_path: Path,
    ae_ckpt_path: Path,
    head_type: str = "mlp",
    max_steps: int = 2730,
    eval_every_steps: int = 91,
    batch_size: int = 128,
    seed: int = 42,
    trials: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Run up to 8 hyperparameter trials at 100% labels, select best by VAL Macro-F1,
    and evaluate the winning checkpoint once on TEST.
    """
    trial_list = (trials or DEFAULT_TRIALS)[:8]
    device = get_device()
    base_encoder, ae_cfg = load_base_encoder_from_checkpoint(ae_ckpt_path, device="cpu")
    latent_dim = int(ae_cfg.get("latent_dim", base_encoder.latent_dim))
    mean, std = load_channel_stats(npz_path)
    train_tf, eval_tf = build_transforms(mean, std)

    train_ds = NPZImageDataset(npz_path, split="train", transform=train_tf)
    val_ds = NPZImageDataset(npz_path, split="val", transform=eval_tf)
    test_ds = NPZImageDataset(npz_path, split="test", transform=eval_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    trial_results: list[dict[str, Any]] = []
    for t in trial_list:
        t_num = int(t["trial"])
        run_id = f"m1_{classifier_tag}_100pct_t{t_num}"
        set_seed(seed)
        model = EncoderClassifier(
            base_encoder=base_encoder,
            latent_dim=latent_dim,
            head_type=head_type,
            from_scratch=from_scratch,
        )
        cfg = {
            "model_name": f"{classifier_tag}_{head_type}",
            "classifier_tag": classifier_tag,
            "from_scratch": from_scratch,
            "ae_checkpoint": str(ae_ckpt_path) if not from_scratch else None,
            "latent_dim": latent_dim,
            "head_type": head_type,
            "label_fraction": 1.0,
            "seed": seed,
            "batch_size": batch_size,
            "max_steps": max_steps,
            "eval_every_steps": eval_every_steps,
            "patience": 8,
            "lr_encoder": float(t["lr_encoder"]),
            "lr_head": float(t["lr_head"]),
            "weight_decay": float(t["weight_decay"]),
        }
        res = train_step_based(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=None,  # Evaluate TEST only once for the winning trial
            run_id=run_id,
            config=cfg,
            register_ckpt=False,
        )
        trial_results.append({"trial": t_num, "config": cfg, **res})

    winner = max(trial_results, key=lambda r: r["metrics"]["val_macro_f1"])
    # Load winning model and evaluate once on TEST
    win_model = EncoderClassifier(
        base_encoder=base_encoder,
        latent_dim=latent_dim,
        head_type=head_type,
        from_scratch=from_scratch,
    ).to(device)
    win_ckpt = torch.load(str(winner["checkpoint_path"]), map_location=device, weights_only=False)
    win_model.load_state_dict(win_ckpt["model_state_dict"])
    test_metrics = evaluate_classifier(win_model, test_loader, device)

    win_run_id = f"m1_{classifier_tag}_100pct_best"
    best_ckpt_path = PROJECT_ROOT / "checkpoints" / f"{win_run_id}_best.pt"
    torch.save(win_ckpt, best_ckpt_path)
    win_metrics = dict(winner["metrics"])
    win_metrics["test_top1_acc"] = round(test_metrics["top1_acc"], 6)
    win_metrics["test_macro_f1"] = round(test_metrics["macro_f1"], 6)
    win_metrics["test_loss"] = round(test_metrics["loss"], 6)
    save_run_record(
        run_id=win_run_id,
        member="Hazem",
        config=winner["config"],
        metrics=win_metrics,
        session_time_sec=0.0,
        peak_gpu_memory_mb=0.0,
        status="completed",
        extra={"winning_trial": winner["trial"], "checkpoint": str(best_ckpt_path)},
    )
    register_checkpoint(
        checkpoint_path=best_ckpt_path,
        checkpoint_id=win_run_id,
        run_id=win_run_id,
        member="Hazem",
        milestone="M1",
        model_name=str(winner["config"]["model_name"]),
        val_metric_name="val_macro_f1",
        val_metric_value=win_metrics["val_macro_f1"],
    )

    return {"winner": winner, "test_metrics": test_metrics, "trials": trial_results}


def run_10pct_three_seeds(
    classifier_tag: str,
    from_scratch: bool,
    npz_path: Path,
    ae_ckpt_path: Path,
    winning_cfg: dict[str, Any],
    seeds: list[int] | None = None,
    idx_path: Path | None = None,
) -> dict[str, Any]:
    """
    Train Classifier 2 or Classifier 3 on the 10% stratified TRAIN subset across 3 seeds
    using the exact same max_steps and hyperparameters as 100% labels.
    """
    seed_list = seeds or DEFAULT_SEEDS
    split_file = idx_path if idx_path is not None else (PROJECT_ROOT / "data" / "splits" / "train_10pct_idx.json")
    raw_idx = json.loads(split_file.read_text(encoding="utf-8"))
    subset_idx = raw_idx["indices_into_X_train"] if isinstance(raw_idx, dict) else raw_idx

    base_encoder, ae_cfg = load_base_encoder_from_checkpoint(ae_ckpt_path, device="cpu")
    latent_dim = int(ae_cfg.get("latent_dim", base_encoder.latent_dim))
    head_type = str(winning_cfg.get("head_type", "mlp"))
    batch_size = int(winning_cfg.get("batch_size", 128))
    max_steps = int(winning_cfg.get("max_steps", 2730))
    eval_every_steps = int(winning_cfg.get("eval_every_steps", 91))

    mean, std = load_channel_stats(npz_path)
    train_tf, eval_tf = build_transforms(mean, std)
    train_ds = NPZImageDataset(npz_path, split="train", subset_indices=subset_idx, transform=train_tf)
    val_ds = NPZImageDataset(npz_path, split="val", transform=eval_tf)
    test_ds = NPZImageDataset(npz_path, split="test", transform=eval_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    per_seed: list[dict[str, Any]] = []
    for s in seed_list:
        run_id = f"m1_{classifier_tag}_10pct_seed{s}"
        set_seed(s)
        model = EncoderClassifier(
            base_encoder=base_encoder,
            latent_dim=latent_dim,
            head_type=head_type,
            from_scratch=from_scratch,
        )
        cfg = dict(winning_cfg)
        cfg.update({"label_fraction": 0.1, "seed": s, "max_steps": max_steps, "eval_every_steps": eval_every_steps})
        res = train_step_based(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            run_id=run_id,
            config=cfg,
            register_ckpt=(s == seed_list[0]),
        )
        per_seed.append(res["metrics"])

    summary = {
        "classifier": classifier_tag,
        "seeds": seed_list,
        "val_top1_acc_mean": float(np.mean([m["val_top1_acc"] for m in per_seed])),
        "val_top1_acc_std": float(np.std([m["val_top1_acc"] for m in per_seed], ddof=1)),
        "val_macro_f1_mean": float(np.mean([m["val_macro_f1"] for m in per_seed])),
        "val_macro_f1_std": float(np.std([m["val_macro_f1"] for m in per_seed], ddof=1)),
        "test_top1_acc_mean": float(np.mean([m["test_top1_acc"] for m in per_seed])),
        "test_top1_acc_std": float(np.std([m["test_top1_acc"] for m in per_seed], ddof=1)),
        "test_macro_f1_mean": float(np.mean([m["test_macro_f1"] for m in per_seed])),
        "test_macro_f1_std": float(np.std([m["test_macro_f1"] for m in per_seed], ddof=1)),
        "per_seed": per_seed,
    }
    out_path = PROJECT_ROOT / "results" / "tables" / f"m1_{classifier_tag}_10pct_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def save_trials_csv(trials: list[dict[str, Any]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = ["trial", "run_id", "lr_encoder", "lr_head", "weight_decay", "best_step", "val_top1_acc", "val_macro_f1"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in trials:
            w.writerow({
                "trial": r["trial"],
                "run_id": r["run_id"],
                "lr_encoder": r["config"]["lr_encoder"],
                "lr_head": r["config"]["lr_head"],
                "weight_decay": r["config"]["weight_decay"],
                "best_step": r["metrics"]["best_step"],
                "val_top1_acc": r["metrics"]["val_top1_acc"],
                "val_macro_f1": r["metrics"]["val_macro_f1"],
            })


def main() -> None:
    parser = argparse.ArgumentParser(description="Hazem M1: Classifier 2 (Fine-Tuned) & Classifier 3 (Random Init)")
    parser.add_argument("--mode", choices=["c3_100", "c2_100", "c3_10", "c2_10", "all"], default="all")
    parser.add_argument("--npz", type=Path, default=PROJECT_ROOT / "data" / "imagenet10_64x64.npz")
    parser.add_argument("--ae-ckpt", type=Path, default=PROJECT_ROOT / "checkpoints" / "ae_run3_latent256_best.pt")
    parser.add_argument("--head-type", choices=["linear", "mlp"], default="mlp")
    parser.add_argument("--max-steps", type=int, default=2730)
    parser.add_argument("--eval-every", type=int, default=91)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    if not args.npz.exists():
        raise FileNotFoundError(
            f"Dataset archive not found at {args.npz}. "
            "Download imagenet10_64x64.npz from Team T27 Google Drive and place it in data/."
        )

    c3_win_cfg: dict[str, Any] | None = None
    c2_win_cfg: dict[str, Any] | None = None

    if args.mode in {"c3_100", "all"}:
        res3 = run_100pct_trials(
            "c3_random_init", True, args.npz, args.ae_ckpt,
            head_type=args.head_type, max_steps=args.max_steps,
            eval_every_steps=args.eval_every, batch_size=args.batch_size,
        )
        save_trials_csv(res3["trials"], PROJECT_ROOT / "results" / "tables" / "m1_c3_100pct_trials.csv")
        c3_win_cfg = res3["winner"]["config"]

    if args.mode in {"c2_100", "all"}:
        res2 = run_100pct_trials(
            "c2_finetuned", False, args.npz, args.ae_ckpt,
            head_type=args.head_type, max_steps=args.max_steps,
            eval_every_steps=args.eval_every, batch_size=args.batch_size,
        )
        save_trials_csv(res2["trials"], PROJECT_ROOT / "results" / "tables" / "m1_c2_100pct_trials.csv")
        c2_win_cfg = res2["winner"]["config"]

    if args.mode in {"c3_10", "all"}:
        best_c3_json = PROJECT_ROOT / "results" / "runs" / "m1_c3_random_init_100pct_best.json"
        if c3_win_cfg is None and best_c3_json.exists():
            c3_win_cfg = json.loads(best_c3_json.read_text(encoding="utf-8")).get("config")
        cfg = c3_win_cfg or {
            "model_name": f"c3_random_init_{args.head_type}",
            "head_type": args.head_type,
            "batch_size": args.batch_size,
            "max_steps": args.max_steps,
            "eval_every_steps": args.eval_every,
            "lr_encoder": 3e-4,
            "lr_head": 1e-3,
            "weight_decay": 1e-4,
        }
        run_10pct_three_seeds("c3_random_init", True, args.npz, args.ae_ckpt, cfg)

    if args.mode in {"c2_10", "all"}:
        best_c2_json = PROJECT_ROOT / "results" / "runs" / "m1_c2_finetuned_100pct_best.json"
        if c2_win_cfg is None and best_c2_json.exists():
            c2_win_cfg = json.loads(best_c2_json.read_text(encoding="utf-8")).get("config")
        cfg = c2_win_cfg or {
            "model_name": f"c2_finetuned_{args.head_type}",
            "head_type": args.head_type,
            "batch_size": args.batch_size,
            "max_steps": args.max_steps,
            "eval_every_steps": args.eval_every,
            "lr_encoder": 3e-4,
            "lr_head": 1e-3,
            "weight_decay": 1e-4,
        }
        run_10pct_three_seeds("c2_finetuned", False, args.npz, args.ae_ckpt, cfg)


if __name__ == "__main__":
    main()
