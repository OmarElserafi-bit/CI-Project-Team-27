"""
Shared Step-Based Fair-Comparison Training Harness & Statistical Significance Rules
(Youssef Khayrat — Milestone 1 Step 4C & Milestone 2 Shared Infrastructure, Team T27).

Enforces the course's non-negotiable fair-comparison rules across all image-trained
classifiers in Milestone 1 and Milestone 2:
  1. Count STEPS (mini-batch gradient updates), NEVER epochs (Milestone 1 Slide 39):
     100% TRAIN (11,700 images) and 10% TRAIN (1,170 images) receive the exact same
     maximum number of weight updates (`max_steps = 2730` at `batch_size = 128`).
  2. Identical image augmentation & TRAIN-only channel normalization (Slide 40):
     `RandomHorizontalFlip(p=0.5)` + `RandomCrop(64, padding=4, padding_mode="reflect")`
     fitted strictly on TRAIN RGB channel statistics (zero VAL/TEST leakage).
  3. Identical VAL Macro-F1 early stopping (`eval_every_steps = 91`, `patience = 8`).
  4. Auditable JSON run records (`results/runs/<run_id>.json`) written automatically
     for EVERY run — including failed or aborted runs (`status="failed"`).
  5. 3-Seed Statistical Spread Rule at 10% labels (Slide 41):
     Model A is only declared better than Model B when `|Mean_A - Mean_B| > max(SD_A, SD_B)`
     using sample standard deviation (`ddof=1`).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from torchvision import transforms

from src.utils import (
    PROJECT_ROOT,
    compute_train_channel_stats,
    count_parameters,
    get_device,
    register_checkpoint,
    save_run_record,
    set_seed,
)

# Team T27 shared classifier step-budget defaults (matches Step 4B end-to-end protocol)
SHARED_BATCH_SIZE = 128
SHARED_MAX_STEPS = 2730          # 30 epochs * ceil(11700 / 128) = 30 * 91.4 -> 2,730 gradient updates
SHARED_EVAL_EVERY_STEPS = 91     # Evaluate on VAL every 91 gradient updates
SHARED_PATIENCE_EVALS = 8        # Early stopping patience on VAL Macro-F1
SHARED_10PCT_SEEDS = [42, 123, 999]


def load_train_channel_stats(
    npz_path: Path,
    stats_path: Path | None = None,
) -> tuple[list[float], list[float]]:
    """
    Load per-channel RGB mean and std computed strictly on TRAIN (`dataset_stats.json`),
    falling back to `compute_train_channel_stats(npz_path)` if the JSON file is absent.
    """
    target = stats_path if stats_path is not None else (PROJECT_ROOT / "data" / "splits" / "dataset_stats.json")
    if target.exists():
        stats = json.loads(target.read_text(encoding="utf-8"))
        if "train_rgb_mean" in stats and "train_rgb_std" in stats:
            return [float(v) for v in stats["train_rgb_mean"]], [float(v) for v in stats["train_rgb_std"]]
    return compute_train_channel_stats(npz_path)


def build_fair_image_transforms(
    mean: list[float],
    std: list[float],
) -> tuple[transforms.Compose, transforms.Compose]:
    """
    Build the team-wide standard (train_transform, eval_transform) pipeline for 64x64 images.
    Matches Step 4B (`classifiers_end2end.py`) identically so every image-trained classifier
    receives the exact same augmentation and TRAIN-only normalization.
    """
    train_tf = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomCrop(64, padding=4, padding_mode="reflect"),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return train_tf, eval_tf


@torch.no_grad()
def evaluate_image_classifier(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device | str | None = None,
    num_classes: int = 10,
    return_predictions: bool = False,
) -> dict[str, Any]:
    """
    Evaluate an image classifier on VAL or TEST, measuring:
      - Cross-entropy loss
      - Top-1 Accuracy
      - Unweighted Macro-F1 across all 10 classes (Slide 42)
      - Per-image inference latency (`inference_ms_per_img`, CUDA-synchronized)
      - Optional `y_true`, `y_pred`, `probs`, and 10x10 `confusion_matrix`
    """
    dev = torch.device(device) if device is not None else get_device()
    if dev.type == "cuda":
        # Disable Ampere TF32 during evaluation for exact IEEE-754 FP32 reproducibility across GPUs
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")

    total_loss = 0.0
    total_samples = 0
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    for x, y in loader:
        x = x.to(dev, non_blocking=True)
        y_dev = y.to(dev, non_blocking=True)
        logits = model(x)
        total_loss += float(criterion(logits, y_dev).item())
        probs = torch.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)

        all_preds.append(preds.detach().cpu().numpy())
        all_targets.append(y.detach().cpu().numpy())
        if return_predictions:
            all_probs.append(probs.detach().cpu().numpy())
        total_samples += int(y.size(0))

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed_sec = time.perf_counter() - t0
    inference_ms_per_img = (elapsed_sec * 1000.0) / max(total_samples, 1)

    y_true = np.concatenate(all_targets) if all_targets else np.array([], dtype=np.int64)
    y_pred = np.concatenate(all_preds) if all_preds else np.array([], dtype=np.int64)

    top1_acc = float(accuracy_score(y_true, y_pred)) if total_samples > 0 else 0.0
    macro_f1 = (
        float(f1_score(y_true, y_pred, average="macro", labels=list(range(num_classes)), zero_division=0))
        if total_samples > 0
        else 0.0
    )

    out: dict[str, Any] = {
        "loss": round(total_loss / max(total_samples, 1), 6),
        "top1_acc": round(top1_acc, 6),
        "macro_f1": round(macro_f1, 6),
        "inference_ms_per_img": round(inference_ms_per_img, 5),
        "num_samples": int(total_samples),
    }
    if return_predictions:
        cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
        out["y_true"] = y_true
        out["y_pred"] = y_pred
        out["probs"] = np.concatenate(all_probs, axis=0) if all_probs else np.zeros((0, num_classes), dtype=np.float32)
        out["confusion_matrix"] = cm
    return out


def is_real_difference_3seeds(
    scores_a: list[float] | np.ndarray,
    scores_b: list[float] | np.ndarray,
) -> tuple[bool, dict[str, float | bool]]:
    """
    Milestone 1 Slide 41 & Project Brief Page 4 Statistical Spread Rule:
    Only declare one model better than another at 10% labels if the absolute
    difference in 3-seed means strictly exceeds the larger of the two sample
    standard deviations (`|Mean_A - Mean_B| > max(SD_A, SD_B)`, `ddof=1`).
    """
    arr_a = np.asarray(scores_a, dtype=np.float64)
    arr_b = np.asarray(scores_b, dtype=np.float64)
    if arr_a.size < 2 or arr_b.size < 2:
        raise ValueError("3-seed statistical comparison requires at least 2 seed runs per model.")

    mean_a = float(np.mean(arr_a))
    sd_a = float(np.std(arr_a, ddof=1))
    mean_b = float(np.mean(arr_b))
    sd_b = float(np.std(arr_b, ddof=1))
    gap = abs(mean_a - mean_b)
    max_sd = max(sd_a, sd_b)
    is_real = bool(gap > max_sd)

    return is_real, {
        "mean_a": round(mean_a, 6),
        "sd_a": round(sd_a, 6),
        "mean_b": round(mean_b, 6),
        "sd_b": round(sd_b, 6),
        "abs_mean_gap": round(gap, 6),
        "max_sd": round(max_sd, 6),
        "is_real_difference": is_real,
    }


@dataclass
class StepTrainerConfig:
    """Configuration contract for fair step-based classifier training."""

    run_id: str
    member: str = "Youssef"
    milestone: str = "M1"
    model_name: str = "Classifier"
    seed: int = 42
    max_steps: int = SHARED_MAX_STEPS
    eval_every_steps: int = SHARED_EVAL_EVERY_STEPS
    patience_evals: int = SHARED_PATIENCE_EVALS
    grad_clip_norm: float | None = None


class StepTrainer:
    """
    Unified step-based trainer enforcing identical gradient-update budgets,
    VAL Macro-F1 early stopping, peak VRAM tracking, SHA-256 checkpoint registration,
    and JSON run-record persistence (including failed runs).
    """

    def __init__(
        self,
        trainer_cfg: StepTrainerConfig,
        full_config_dict: dict[str, Any],
        ckpt_dir: Path | None = None,
        runs_dir: Path | None = None,
        checkpoints_csv: Path | None = None,
        register_ckpt: bool = True,
        cloud_url: str | None = None,
    ):
        self.cfg = trainer_cfg
        self.full_config = dict(full_config_dict)
        self.ckpt_dir = ckpt_dir if ckpt_dir is not None else (PROJECT_ROOT / "checkpoints")
        self.runs_dir = runs_dir if runs_dir is not None else (PROJECT_ROOT / "results" / "runs")
        self.checkpoints_csv = checkpoints_csv
        self.register_ckpt = register_ckpt
        self.cloud_url = cloud_url

    def fit(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        test_loader: DataLoader | None = None,
        device: torch.device | str | None = None,
    ) -> dict[str, Any]:
        dev = torch.device(device) if device is not None else get_device()
        set_seed(int(self.cfg.seed))
        model = model.to(dev)
        criterion = nn.CrossEntropyLoss()

        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
            torch.cuda.synchronize(dev)

        best_val_f1 = -1.0
        best_val_acc = 0.0
        best_step = 0
        best_state: dict[str, torch.Tensor] | None = None
        no_improve = 0
        history: list[dict[str, float | int]] = []

        t0 = time.perf_counter()
        step = 0
        train_iter = iter(train_loader)
        running_loss = 0.0
        running_samples = 0

        try:
            for step in range(1, int(self.cfg.max_steps) + 1):
                model.train()
                try:
                    x, y = next(train_iter)
                except StopIteration:
                    train_iter = iter(train_loader)
                    x, y = next(train_iter)

                x = x.to(dev, non_blocking=True)
                y = y.to(dev, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                logits = model(x)
                loss = criterion(logits, y)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss={loss.item()} at step={step}")

                loss.backward()
                if self.cfg.grad_clip_norm is not None and self.cfg.grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), self.cfg.grad_clip_norm)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

                bs = int(x.size(0))
                running_loss += float(loss.item()) * bs
                running_samples += bs

                if step % max(1, int(self.cfg.eval_every_steps)) == 0 or step == int(self.cfg.max_steps):
                    val_eval = evaluate_image_classifier(model, val_loader, device=dev)
                    avg_train_loss = running_loss / max(running_samples, 1)
                    running_loss = 0.0
                    running_samples = 0

                    history.append(
                        {
                            "step": int(step),
                            "train_loss": round(avg_train_loss, 6),
                            "val_loss": val_eval["loss"],
                            "val_top1_acc": val_eval["top1_acc"],
                            "val_macro_f1": val_eval["macro_f1"],
                        }
                    )

                    if val_eval["macro_f1"] > best_val_f1 + 1e-6:
                        best_val_f1 = float(val_eval["macro_f1"])
                        best_val_acc = float(val_eval["top1_acc"])
                        best_step = int(step)
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        no_improve = 0
                    else:
                        no_improve += 1
                        if no_improve >= int(self.cfg.patience_evals):
                            break

        except Exception as exc:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            elapsed_fail = time.perf_counter() - t0
            peak_fail_mb = torch.cuda.max_memory_allocated(dev) / (1024 ** 2) if dev.type == "cuda" else 0.0
            save_run_record(
                run_id=self.cfg.run_id,
                member=self.cfg.member,
                config=self.full_config,
                metrics={"failed_at_step": int(step), "error": str(exc)},
                session_time_sec=elapsed_fail,
                peak_gpu_memory_mb=peak_fail_mb,
                status="failed",
                extra={"history": history},
                runs_dir=self.runs_dir,
            )
            raise

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        training_time_sec = time.perf_counter() - t0
        peak_gpu_memory_mb = torch.cuda.max_memory_allocated(dev) / (1024 ** 2) if dev.type == "cuda" else 0.0

        if best_state is not None:
            model.load_state_dict(best_state)

        final_val = evaluate_image_classifier(model, val_loader, device=dev)
        final_test = evaluate_image_classifier(model, test_loader, device=dev) if test_loader is not None else None

        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_name = f"{self.cfg.run_id}.pt" if self.cfg.run_id.endswith("_best") else f"{self.cfg.run_id}_best.pt"
        best_ckpt_path = self.ckpt_dir / ckpt_name
        torch.save(
            {
                "run_id": self.cfg.run_id,
                "model_name": self.cfg.model_name,
                "model_state_dict": model.state_dict(),
                "config": self.full_config,
                "best_step": best_step,
                "best_val_macro_f1": final_val["macro_f1"],
                "best_val_top1_acc": final_val["top1_acc"],
                "history": history,
            },
            best_ckpt_path,
        )

        param_counts = count_parameters(model)
        metrics: dict[str, Any] = {
            "best_step": int(best_step),
            "steps_completed": int(history[-1]["step"]) if history else int(step),
            "val_top1_acc": final_val["top1_acc"],
            "val_macro_f1": final_val["macro_f1"],
            "val_loss": final_val["loss"],
            "val_inference_ms_per_img": final_val["inference_ms_per_img"],
            "params": param_counts,
        }
        if final_test is not None:
            metrics["test_top1_acc"] = final_test["top1_acc"]
            metrics["test_macro_f1"] = final_test["macro_f1"]
            metrics["test_loss"] = final_test["loss"]
            metrics["inference_ms_per_img"] = final_test["inference_ms_per_img"]
        else:
            metrics["inference_ms_per_img"] = final_val["inference_ms_per_img"]

        sha256_hash: str | None = None
        if self.register_ckpt:
            url = (
                self.cloud_url
                or f"https://github.com/OmarElserafi-bit/CI-Project-Team-27/blob/main/checkpoints/{best_ckpt_path.name}"
            )
            sha256_hash = register_checkpoint(
                checkpoint_path=best_ckpt_path,
                checkpoint_id=f"ckpt_{self.cfg.run_id}",
                run_id=self.cfg.run_id,
                member=self.cfg.member,
                milestone=self.cfg.milestone,
                model_name=self.cfg.model_name,
                val_metric_name="val_macro_f1",
                val_metric_value=final_val["macro_f1"],
                cloud_url=url,
                csv_path=self.checkpoints_csv,
            )

        extra_payload: dict[str, Any] = {
            "checkpoint": f"checkpoints/{best_ckpt_path.name}",
            "history": history,
        }
        if sha256_hash is not None:
            extra_payload["checkpoint_sha256"] = sha256_hash

        save_run_record(
            run_id=self.cfg.run_id,
            member=self.cfg.member,
            config=self.full_config,
            metrics=metrics,
            session_time_sec=training_time_sec,
            peak_gpu_memory_mb=peak_gpu_memory_mb,
            status="completed",
            extra=extra_payload,
            runs_dir=self.runs_dir,
        )

        return {
            "run_id": self.cfg.run_id,
            "model": model,
            "checkpoint_path": best_ckpt_path,
            "checkpoint_sha256": sha256_hash,
            "training_time_sec": round(training_time_sec, 3),
            "peak_gpu_memory_mb": round(peak_gpu_memory_mb, 2),
            "metrics": metrics,
            "history": history,
        }


def train_by_steps(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    max_steps: int = SHARED_MAX_STEPS,
    eval_every_steps: int = SHARED_EVAL_EVERY_STEPS,
    patience_evals: int = SHARED_PATIENCE_EVALS,
    seed: int = 42,
    run_id: str = "step_run",
    member: str = "Youssef",
    milestone: str = "M1",
    model_name: str = "Classifier",
    config: dict[str, Any] | None = None,
    test_loader: DataLoader | None = None,
    device: torch.device | str | None = None,
    ckpt_dir: Path | None = None,
    runs_dir: Path | None = None,
    checkpoints_csv: Path | None = None,
    register_ckpt: bool = False,
) -> dict[str, Any]:
    """Functional wrapper around `StepTrainer` for concise experiment scripts & tests."""
    full_cfg = dict(config or {})
    full_cfg.setdefault("seed", seed)
    full_cfg.setdefault("max_steps", max_steps)
    full_cfg.setdefault("eval_every_steps", eval_every_steps)
    full_cfg.setdefault("patience", patience_evals)

    trainer = StepTrainer(
        trainer_cfg=StepTrainerConfig(
            run_id=run_id,
            member=member,
            milestone=milestone,
            model_name=model_name,
            seed=seed,
            max_steps=max_steps,
            eval_every_steps=eval_every_steps,
            patience_evals=patience_evals,
        ),
        full_config_dict=full_cfg,
        ckpt_dir=ckpt_dir,
        runs_dir=runs_dir,
        checkpoints_csv=checkpoints_csv,
        register_ckpt=register_ckpt,
    )
    return trainer.fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        test_loader=test_loader,
        device=device,
    )
