"""
Milestone 1 — Step 4A: Classifier 1 — Frozen Encoder Probes (Moaz, Team T27)

Implements:
  1. One-time frozen latent extraction from the chosen Step 2 autoencoder checkpoint
     (un-augmented TRAIN, VAL, TEST encoded once; always uses posterior mean `mu`,
     never a stochastic sample `z`).
  2. Classifier 1A — Linear Probe: Linear(latent_dim, 10)
     - <= 8 hyperparameter trials at 100% of TRAIN labels (every trial logged).
     - Winner chosen strictly by VAL Macro-F1 and evaluated once on TEST (Table 1.3).
  3. Classifier 1B — MLP Probe (1 hidden layer + ReLU):
     - <= 8 hyperparameter trials at 100% of TRAIN labels ONLY (every trial logged).
     - Winner chosen strictly by VAL Macro-F1 and evaluated once on TEST (Table 1.3).
  4. Label Efficiency Study — Linear Probe at 10% of TRAIN labels (3 seeds):
     - Reuses the winning 100% Linear Probe hyperparameters UNCHANGED.
     - Trains on the shared 10% class-stratified TRAIN subset across 3 seeds
       with the exact same step budget (max_steps) and early-stopping rule.
     - Reports Mean +/- SD (ddof=1) of Top-1 Accuracy and Macro-F1 on VAL & TEST (Table 1.4).

Fair-comparison rules enforced:
  - Counts training STEPS (mini-batch weight updates), never epochs.
  - Latent standardisation (if enabled) is fitted on the active TRAIN split ONLY (zero leakage).
  - TEST is never touched for hyperparameter selection or early stopping.
  - Every trial and seed run writes a structured JSON record to results/runs/<run_id>.json.
  - Winning probe checkpoints are saved to checkpoints/*_best.pt and hashed in results/checkpoints.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

from src.autoencoder import ConvAutoencoder
from src.utils import (
    NPZImageDataset,
    PROJECT_ROOT,
    count_parameters,
    get_device,
    register_checkpoint,
    save_run_record,
    set_seed,
)


# ---------------------------------------------------------------------------
# Probe Architectures (Milestone 1 Slides 31 & 33)
# ---------------------------------------------------------------------------


class LinearProbe(nn.Module):
    """Head A (Slide 31): Single linear layer mapping latent_dim -> num_classes logits."""

    def __init__(self, latent_dim: int = 256, num_classes: int = 10):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        self.fc = nn.Linear(latent_dim, num_classes)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.fc(z)


class MLPProbe(nn.Module):
    """Head B (Slide 31): Small MLP with ONE hidden layer, ReLU, and Dropout."""

    def __init__(
        self,
        latent_dim: int = 256,
        hidden_dim: int = 256,
        dropout: float = 0.2,
        num_classes: int = 10,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.num_classes = num_classes
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


# ---------------------------------------------------------------------------
# Frozen Encoder Loading & One-Time Latent Extraction (Slide 33)
# ---------------------------------------------------------------------------


def load_frozen_autoencoder(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[ConvAutoencoder, dict[str, Any]]:
    """
    Load a trained ConvAutoencoder checkpoint, freeze every parameter, and set eval mode.
    Returns (frozen_model, ae_config).
    """
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    ae_cfg = ckpt["config"]
    channels = tuple(ae_cfg.get("channels", [32, 64, 128]))
    model = ConvAutoencoder(
        latent_dim=int(ae_cfg.get("latent_dim", 64)),
        channels=channels,
        is_vae=bool(ae_cfg.get("is_vae", False)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    return model, ae_cfg


@torch.no_grad()
def extract_split_latents(
    model: ConvAutoencoder,
    loader: DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """
    Encode an un-augmented image split ONCE with the frozen encoder.
    Always returns the deterministic posterior mean `mu` (never a stochastic sample `z`).

    Returns:
        (Z: float32 [N, latent_dim] on CPU, y: int64 [N] on CPU, encode_ms_per_img: float)
    """
    model.eval()
    all_mu: list[torch.Tensor] = []
    all_y: list[torch.Tensor] = []

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    n_imgs = 0

    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        mu, _ = model.encode(imgs)
        all_mu.append(mu.detach().cpu().float())
        all_y.append(labels.detach().cpu().long())
        n_imgs += int(labels.size(0))

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    encode_ms_per_img = ((time.perf_counter() - t0) * 1000.0) / max(n_imgs, 1)

    return torch.cat(all_mu, dim=0), torch.cat(all_y, dim=0), encode_ms_per_img


def cache_or_load_frozen_latents(
    checkpoint_path: Path,
    npz_path: Path,
    cache_dir: Path,
    device: torch.device,
    batch_size: int = 256,
    force_recompute: bool = False,
) -> dict[str, Any]:
    """
    Encode un-augmented TRAIN, VAL, and TEST splits once using the frozen encoder
    and cache them as Z_train.pt, Z_val.pt, Z_test.pt (plus metadata).
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "latents_meta.json"
    split_files = {
        "train": cache_dir / "Z_train.pt",
        "val": cache_dir / "Z_val.pt",
        "test": cache_dir / "Z_test.pt",
    }

    if not force_recompute and meta_path.exists() and all(p.exists() for p in split_files.values()):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        out: dict[str, Any] = {"meta": meta}
        for split, path in split_files.items():
            blob = torch.load(path, map_location="cpu", weights_only=False)
            out[f"Z_{split}"] = blob["Z"]
            out[f"y_{split}"] = blob["y"]
        return out

    model, ae_cfg = load_frozen_autoencoder(checkpoint_path, device)
    enc_params = count_parameters(model.encoder)["total"]

    out = {}
    encode_ms: dict[str, float] = {}
    for split in ("train", "val", "test"):
        ds = NPZImageDataset(npz_path, split=split, transform=None)
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )
        Z, y, ms_per_img = extract_split_latents(model, loader, device)
        torch.save({"Z": Z, "y": y}, split_files[split])
        out[f"Z_{split}"] = Z
        out[f"y_{split}"] = y
        encode_ms[split] = round(ms_per_img, 5)

    meta = {
        "encoder_checkpoint": str(checkpoint_path),
        "ae_run_id": str(ae_cfg.get("run_id", checkpoint_path.stem)),
        "latent_dim": int(model.latent_dim),
        "is_vae": bool(model.is_vae),
        "encoder_num_parameters": int(enc_params),
        "encode_ms_per_img": encode_ms,
        "counts": {
            "train": int(out["Z_train"].size(0)),
            "val": int(out["Z_val"].size(0)),
            "test": int(out["Z_test"].size(0)),
        },
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    out["meta"] = meta
    return out


def load_train_10pct_indices(npz_path: Path, splits_10pct_json: Path | None = None) -> np.ndarray:
    """Load the team's shared fixed-seed 10% stratified TRAIN indices."""
    if splits_10pct_json is not None and splits_10pct_json.exists():
        data = json.loads(splits_10pct_json.read_text(encoding="utf-8"))
        return np.asarray(data["indices_into_X_train"], dtype=np.int64)
    npz = np.load(str(npz_path))
    return np.asarray(npz["train_10pct_idx"], dtype=np.int64)


def standardize_latents_train_only(
    Z_train: torch.Tensor,
    Z_val: torch.Tensor,
    Z_test: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fit per-dimension mean & std strictly on the active TRAIN split (zero VAL/TEST leakage)
    and apply the same transform to TRAIN, VAL, and TEST.
    """
    mean = Z_train.mean(dim=0, keepdim=True)
    std = Z_train.std(dim=0, unbiased=False, keepdim=True).clamp(min=eps)
    return (Z_train - mean) / std, (Z_val - mean) / std, (Z_test - mean) / std, mean.squeeze(0), std.squeeze(0)


# ---------------------------------------------------------------------------
# Step-Based Probe Training & Evaluation (Slides 39-42)
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_probe(
    model: nn.Module,
    Z: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    batch_size: int = 512,
) -> dict[str, Any]:
    """Compute Top-1 Accuracy, Macro-F1, Cross-Entropy loss, and probe inference time."""
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    ds = TensorDataset(Z, y)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    preds: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    total_loss = 0.0
    n_samples = 0

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for zb, yb in loader:
        zb = zb.to(device, non_blocking=True)
        yb_dev = yb.to(device, non_blocking=True)
        logits = model(zb)
        total_loss += float(criterion(logits, yb_dev).item())
        preds.append(logits.argmax(dim=1).cpu().numpy())
        targets.append(yb.numpy())
        n_samples += int(yb.size(0))

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    probe_ms_per_img = ((time.perf_counter() - t0) * 1000.0) / max(n_samples, 1)

    y_pred = np.concatenate(preds)
    y_true = np.concatenate(targets)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    avg_loss = total_loss / max(n_samples, 1)

    return {
        "top1_acc": round(acc, 6),
        "macro_f1": round(macro_f1, 6),
        "loss": round(avg_loss, 6),
        "probe_inference_ms_per_img": round(probe_ms_per_img, 5),
        "y_pred": y_pred,
    }


def _make_optimizer(name: str, params, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    opt = name.lower()
    if opt == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if opt == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if opt == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=True, weight_decay=weight_decay)
    raise ValueError(f"Unsupported probe optimizer: {name}")


def train_probe_by_steps(
    model: nn.Module,
    Z_train: torch.Tensor,
    y_train: torch.Tensor,
    Z_val: torch.Tensor,
    y_val: torch.Tensor,
    lr: float,
    weight_decay: float,
    optimizer_name: str = "adamw",
    batch_size: int = 128,
    max_steps: int = 3000,
    eval_every_steps: int = 100,
    patience_evals: int = 8,
    seed: int = 42,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """
    Train a probe for a fixed step budget (mini-batch weight updates, NOT epochs)
    with patience-based early stopping on VAL Macro-F1 (Slides 39-40).
    """
    set_seed(seed)
    device = device if device is not None else get_device()
    model = model.to(device)

    eff_batch = min(batch_size, int(Z_train.size(0)))
    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(Z_train, y_train),
        batch_size=eff_batch,
        shuffle=True,
        drop_last=False,
        generator=gen,
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = _make_optimizer(optimizer_name, model.parameters(), lr=lr, weight_decay=weight_decay)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    step = 0
    best_step = 0
    best_val_f1 = -1.0
    best_val_acc = 0.0
    best_state: dict[str, torch.Tensor] | None = None
    bad_evals = 0
    history: dict[str, list[float | int]] = {
        "steps": [],
        "train_loss": [],
        "val_acc": [],
        "val_macro_f1": [],
    }

    train_iter = iter(train_loader)
    running_loss = 0.0
    loss_steps = 0

    model.train()
    while step < max_steps:
        try:
            zb, yb = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            zb, yb = next(train_iter)

        zb = zb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(zb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

        step += 1
        running_loss += float(loss.item())
        loss_steps += 1

        if step % eval_every_steps == 0 or step == max_steps:
            val_eval = evaluate_probe(model, Z_val, y_val, device)
            model.train()

            avg_train_loss = running_loss / max(loss_steps, 1)
            running_loss = 0.0
            loss_steps = 0

            history["steps"].append(step)
            history["train_loss"].append(round(avg_train_loss, 6))
            history["val_acc"].append(val_eval["top1_acc"])
            history["val_macro_f1"].append(val_eval["macro_f1"])

            if val_eval["macro_f1"] > best_val_f1 + 1e-4:
                best_val_f1 = val_eval["macro_f1"]
                best_val_acc = val_eval["top1_acc"]
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad_evals = 0
            else:
                bad_evals += 1
                if bad_evals >= patience_evals:
                    break

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_time_sec = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0

    if best_state is not None:
        model.load_state_dict(best_state)

    final_val = evaluate_probe(model, Z_val, y_val, device)
    return {
        "model": model,
        "best_step": best_step,
        "total_steps": step,
        "training_time_sec": round(train_time_sec, 4),
        "peak_gpu_memory_mb": round(peak_mb, 2),
        "val_top1_acc": final_val["top1_acc"],
        "val_macro_f1": final_val["macro_f1"],
        "val_loss": final_val["loss"],
        "probe_inference_ms_per_img": final_val["probe_inference_ms_per_img"],
        "history": history,
    }


# ---------------------------------------------------------------------------
# Full Step 4A Experiment Runner
# ---------------------------------------------------------------------------


def _build_probe(probe_type: str, latent_dim: int, num_classes: int, trial_cfg: dict[str, Any]) -> nn.Module:
    if probe_type == "linear":
        return LinearProbe(latent_dim=latent_dim, num_classes=num_classes)
    if probe_type == "mlp":
        return MLPProbe(
            latent_dim=latent_dim,
            hidden_dim=int(trial_cfg["hidden_dim"]),
            dropout=float(trial_cfg["dropout"]),
            num_classes=num_classes,
        )
    raise ValueError(f"Unknown probe_type: {probe_type}")


def run_probe_study(
    config: dict[str, Any],
    npz_path: Path | None = None,
    checkpoint_path: Path | None = None,
    splits_10pct_json: Path | None = None,
    cache_dir: Path | None = None,
    checkpoint_out_dir: Path | None = None,
    runs_dir: Path | None = None,
    checkpoints_csv: Path | None = None,
    tables_dir: Path | None = None,
    force_recompute_latents: bool = False,
) -> dict[str, Any]:
    """
    Execute Moaz's complete Milestone 1 Step 4A study:
      1. Cache frozen encoder latents once (un-augmented TRAIN, VAL, TEST).
      2. Linear Probe: <= 8 hyperparameter trials at 100% labels; pick winner on VAL Macro-F1;
         evaluate winner once on TEST.
      3. MLP Probe: <= 8 hyperparameter trials at 100% labels ONLY; pick winner on VAL Macro-F1;
         evaluate winner once on TEST.
      4. Linear Probe (10% labels, 3 seeds): reuse winning 100% Linear Probe hyperparameters
         unchanged across 3 seeds on train_10pct_idx with the exact same max_steps.
    """
    device = get_device()
    member = str(config.get("member", "Moaz"))
    milestone = str(config.get("milestone", "M1"))
    num_classes = int(config.get("num_classes", 10))
    batch_size = int(config.get("batch_size", 128))
    max_steps = int(config.get("max_steps", 3000))
    eval_every = int(config.get("eval_every_steps", 100))
    patience = int(config.get("patience_evals", 8))
    seed_100 = int(config.get("seed_100pct", 42))
    seeds_10 = [int(s) for s in config.get("seeds_10pct", [42, 123, 999])]
    standardize = bool(config.get("standardize_latents", True))

    linear_trials = list(config["linear_trials"])
    mlp_trials = list(config["mlp_trials"])
    assert len(linear_trials) <= 8, f"Linear probe exceeds 8-trial limit: {len(linear_trials)}"
    assert len(mlp_trials) <= 8, f"MLP probe exceeds 8-trial limit: {len(mlp_trials)}"

    npz_path = npz_path or (PROJECT_ROOT / config["npz_path"])
    checkpoint_path = checkpoint_path or (PROJECT_ROOT / config["encoder_checkpoint"])
    splits_10pct_json = splits_10pct_json or (PROJECT_ROOT / config["splits_10pct_json"])
    cache_dir = cache_dir or (PROJECT_ROOT / config["latent_cache_dir"])
    checkpoint_out_dir = checkpoint_out_dir or (PROJECT_ROOT / "checkpoints")
    checkpoint_out_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = tables_dir or (PROJECT_ROOT / "results" / "tables")
    tables_dir.mkdir(parents=True, exist_ok=True)

    # 1. One-time frozen latent extraction
    latents = cache_or_load_frozen_latents(
        checkpoint_path=checkpoint_path,
        npz_path=npz_path,
        cache_dir=cache_dir,
        device=device,
        force_recompute=force_recompute_latents,
    )
    meta = latents["meta"]
    latent_dim = int(meta["latent_dim"])
    enc_params = int(meta["encoder_num_parameters"])
    encode_ms_test = float(meta["encode_ms_per_img"]["test"])

    Z_tr_raw, y_tr_100 = latents["Z_train"], latents["y_train"]
    Z_va_raw, y_va = latents["Z_val"], latents["y_val"]
    Z_te_raw, y_te = latents["Z_test"], latents["y_test"]

    if standardize:
        Z_tr_100, Z_va_100, Z_te_100, mean_100, std_100 = standardize_latents_train_only(
            Z_tr_raw, Z_va_raw, Z_te_raw
        )
    else:
        Z_tr_100, Z_va_100, Z_te_100 = Z_tr_raw, Z_va_raw, Z_te_raw
        mean_100 = torch.zeros(latent_dim)
        std_100 = torch.ones(latent_dim)

    all_trial_rows: list[dict[str, Any]] = []

    # Helper to run <= 8 trials at 100% labels for a given probe family
    def run_family_100pct(probe_type: str, trials: list[dict[str, Any]]) -> dict[str, Any]:
        best_result: dict[str, Any] | None = None
        best_trial_cfg: dict[str, Any] | None = None
        best_model: nn.Module | None = None
        best_run_id = ""

        for t_cfg in trials:
            tid = int(t_cfg["trial_id"])
            run_id = f"probe_{probe_type}_100pct_trial{tid}"
            model = _build_probe(probe_type, latent_dim, num_classes, t_cfg)
            probe_params = count_parameters(model)["trainable"]

            res = train_probe_by_steps(
                model=model,
                Z_train=Z_tr_100,
                y_train=y_tr_100,
                Z_val=Z_va_100,
                y_val=y_va,
                lr=float(t_cfg["lr"]),
                weight_decay=float(t_cfg["weight_decay"]),
                optimizer_name=str(t_cfg.get("optimizer", "adamw")),
                batch_size=batch_size,
                max_steps=max_steps,
                eval_every_steps=eval_every,
                patience_evals=patience,
                seed=seed_100,
                device=device,
            )

            run_config = {
                "run_id": run_id,
                "probe_type": probe_type,
                "label_fraction": 1.0,
                "trial_id": tid,
                "encoder_checkpoint": str(checkpoint_path),
                "ae_run_id": meta["ae_run_id"],
                "latent_dim": latent_dim,
                "standardize_latents": standardize,
                "batch_size": batch_size,
                "max_steps": max_steps,
                "eval_every_steps": eval_every,
                "patience_evals": patience,
                "seed": seed_100,
                **t_cfg,
            }
            metrics = {
                "val_top1_acc": res["val_top1_acc"],
                "val_macro_f1": res["val_macro_f1"],
                "val_loss": res["val_loss"],
                "best_step": res["best_step"],
                "total_steps": res["total_steps"],
                "probe_parameters": probe_params,
                "encoder_parameters_frozen": enc_params,
                "total_parameters": enc_params + probe_params,
                "probe_inference_ms_per_img": res["probe_inference_ms_per_img"],
                "end_to_end_inference_ms_per_img": round(
                    encode_ms_test + res["probe_inference_ms_per_img"], 5
                ),
            }
            save_run_record(
                run_id=run_id,
                member=member,
                config=run_config,
                metrics=metrics,
                session_time_sec=res["training_time_sec"],
                peak_gpu_memory_mb=res["peak_gpu_memory_mb"],
                extra={"history": res["history"]},
                runs_dir=runs_dir,
            )

            all_trial_rows.append(
                {
                    "run_id": run_id,
                    "probe_type": probe_type,
                    "label_fraction": "100%",
                    "trial_or_seed": f"trial_{tid}",
                    "hidden_dim": t_cfg.get("hidden_dim", "-"),
                    "dropout": t_cfg.get("dropout", "-"),
                    "lr": t_cfg["lr"],
                    "weight_decay": t_cfg["weight_decay"],
                    "val_top1_acc": res["val_top1_acc"],
                    "val_macro_f1": res["val_macro_f1"],
                    "test_top1_acc": "",
                    "test_macro_f1": "",
                    "best_step": res["best_step"],
                    "training_time_sec": res["training_time_sec"],
                    "chosen": "",
                }
            )

            if best_result is None or res["val_macro_f1"] > best_result["val_macro_f1"]:
                best_result = res
                best_trial_cfg = dict(t_cfg)
                best_model = res["model"]
                best_run_id = run_id

        assert best_result is not None and best_trial_cfg is not None and best_model is not None

        # Evaluate ONLY the winning trial ONCE on TEST (zero TEST leakage!)
        test_eval = evaluate_probe(best_model, Z_te_100, y_te, device)
        probe_params = count_parameters(best_model)["trainable"]
        win_run_id = f"probe_{probe_type}_100pct_best"
        ckpt_path = checkpoint_out_dir / f"{win_run_id}.pt"

        torch.save(
            {
                "run_id": win_run_id,
                "selected_from_trial": best_run_id,
                "probe_type": probe_type,
                "label_fraction": 1.0,
                "latent_dim": latent_dim,
                "num_classes": num_classes,
                "ae_run_id": meta["ae_run_id"],
                "encoder_checkpoint": str(checkpoint_path),
                "standardize_latents": standardize,
                "latent_mean": mean_100,
                "latent_std": std_100,
                "config": best_trial_cfg,
                "model_state_dict": best_model.state_dict(),
                "val_top1_acc": best_result["val_top1_acc"],
                "val_macro_f1": best_result["val_macro_f1"],
                "test_top1_acc": test_eval["top1_acc"],
                "test_macro_f1": test_eval["macro_f1"],
            },
            ckpt_path,
        )

        sha = register_checkpoint(
            checkpoint_path=ckpt_path,
            checkpoint_id=f"ckpt_{win_run_id}",
            run_id=win_run_id,
            member=member,
            milestone=milestone,
            model_name=f"{probe_type.upper()}Probe(d={latent_dim}, frozen={meta['ae_run_id']})",
            val_metric_name="val_macro_f1",
            val_metric_value=best_result["val_macro_f1"],
            cloud_url=f"https://github.com/OmarElserafi-bit/CI-Project-Team-27/blob/main/checkpoints/{ckpt_path.name}",
            csv_path=checkpoints_csv,
        )

        # Save dedicated final winning run record with TEST metrics
        final_metrics = {
            "val_top1_acc": best_result["val_top1_acc"],
            "val_macro_f1": best_result["val_macro_f1"],
            "test_top1_acc": test_eval["top1_acc"],
            "test_macro_f1": test_eval["macro_f1"],
            "best_step": best_result["best_step"],
            "total_steps": best_result["total_steps"],
            "probe_parameters": probe_params,
            "encoder_parameters_frozen": enc_params,
            "total_parameters": enc_params + probe_params,
            "probe_inference_ms_per_img": test_eval["probe_inference_ms_per_img"],
            "end_to_end_inference_ms_per_img": round(
                encode_ms_test + test_eval["probe_inference_ms_per_img"], 5
            ),
        }
        save_run_record(
            run_id=win_run_id,
            member=member,
            config={
                "run_id": win_run_id,
                "selected_from_trial": best_run_id,
                "probe_type": probe_type,
                "label_fraction": 1.0,
                "ae_run_id": meta["ae_run_id"],
                "latent_dim": latent_dim,
                "standardize_latents": standardize,
                "batch_size": batch_size,
                "max_steps": max_steps,
                "eval_every_steps": eval_every,
                "patience_evals": patience,
                "seed": seed_100,
                **best_trial_cfg,
            },
            metrics=final_metrics,
            session_time_sec=best_result["training_time_sec"],
            peak_gpu_memory_mb=best_result["peak_gpu_memory_mb"],
            extra={"best_checkpoint": str(ckpt_path), "checkpoint_sha256": sha},
            runs_dir=runs_dir,
        )

        # Mark chosen row in summary
        for row in all_trial_rows:
            if row["run_id"] == best_run_id:
                row["chosen"] = "YES"
                row["test_top1_acc"] = test_eval["top1_acc"]
                row["test_macro_f1"] = test_eval["macro_f1"]

        return {
            "run_id": win_run_id,
            "selected_from_trial": best_run_id,
            "winning_config": best_trial_cfg,
            "metrics": final_metrics,
            "training_time_sec": best_result["training_time_sec"],
            "peak_gpu_memory_mb": best_result["peak_gpu_memory_mb"],
            "checkpoint": str(ckpt_path),
            "checkpoint_sha256": sha,
        }

    # 2. Classifier 1A: Linear Probe at 100% labels (<= 8 trials)
    linear_100 = run_family_100pct("linear", linear_trials)

    # 3. Classifier 1B: MLP Probe at 100% labels ONLY (<= 8 trials)
    mlp_100 = run_family_100pct("mlp", mlp_trials)

    # 4. Label Efficiency: Linear Probe at 10% labels (3 seeds, winning 100% config UNCHANGED)
    idx_10 = load_train_10pct_indices(npz_path, splits_10pct_json)
    Z_tr_10_raw = Z_tr_raw[idx_10]
    y_tr_10 = y_tr_100[idx_10]

    if standardize:
        # Fit standardisation strictly on the 10% labelled subset (zero leakage)
        Z_tr_10, Z_va_10, Z_te_10, mean_10, std_10 = standardize_latents_train_only(
            Z_tr_10_raw, Z_va_raw, Z_te_raw
        )
    else:
        Z_tr_10, Z_va_10, Z_te_10 = Z_tr_10_raw, Z_va_raw, Z_te_raw
        mean_10 = torch.zeros(latent_dim)
        std_10 = torch.ones(latent_dim)

    win_lin_cfg = linear_100["winning_config"]
    seed_results: list[dict[str, Any]] = []

    for seed in seeds_10:
        run_id = f"probe_linear_10pct_seed{seed}"
        model = LinearProbe(latent_dim=latent_dim, num_classes=num_classes)
        probe_params = count_parameters(model)["trainable"]

        res = train_probe_by_steps(
            model=model,
            Z_train=Z_tr_10,
            y_train=y_tr_10,
            Z_val=Z_va_10,
            y_val=y_va,
            lr=float(win_lin_cfg["lr"]),
            weight_decay=float(win_lin_cfg["weight_decay"]),
            optimizer_name=str(win_lin_cfg.get("optimizer", "adamw")),
            batch_size=batch_size,
            max_steps=max_steps,
            eval_every_steps=eval_every,
            patience_evals=patience,
            seed=seed,
            device=device,
        )
        test_eval = evaluate_probe(res["model"], Z_te_10, y_te, device)

        ckpt_path = checkpoint_out_dir / f"{run_id}_best.pt"
        torch.save(
            {
                "run_id": run_id,
                "probe_type": "linear",
                "label_fraction": 0.10,
                "seed": seed,
                "latent_dim": latent_dim,
                "num_classes": num_classes,
                "ae_run_id": meta["ae_run_id"],
                "encoder_checkpoint": str(checkpoint_path),
                "standardize_latents": standardize,
                "latent_mean": mean_10,
                "latent_std": std_10,
                "config": win_lin_cfg,
                "model_state_dict": res["model"].state_dict(),
                "val_top1_acc": res["val_top1_acc"],
                "val_macro_f1": res["val_macro_f1"],
                "test_top1_acc": test_eval["top1_acc"],
                "test_macro_f1": test_eval["macro_f1"],
            },
            ckpt_path,
        )

        sha = register_checkpoint(
            checkpoint_path=ckpt_path,
            checkpoint_id=f"ckpt_{run_id}",
            run_id=run_id,
            member=member,
            milestone=milestone,
            model_name=f"LINEARProbe_10pct(d={latent_dim}, seed={seed})",
            val_metric_name="val_macro_f1",
            val_metric_value=res["val_macro_f1"],
            cloud_url=f"https://github.com/OmarElserafi-bit/CI-Project-Team-27/blob/main/checkpoints/{ckpt_path.name}",
            csv_path=checkpoints_csv,
        )

        metrics = {
            "val_top1_acc": res["val_top1_acc"],
            "val_macro_f1": res["val_macro_f1"],
            "test_top1_acc": test_eval["top1_acc"],
            "test_macro_f1": test_eval["macro_f1"],
            "best_step": res["best_step"],
            "total_steps": res["total_steps"],
            "probe_parameters": probe_params,
            "encoder_parameters_frozen": enc_params,
            "total_parameters": enc_params + probe_params,
            "probe_inference_ms_per_img": test_eval["probe_inference_ms_per_img"],
            "end_to_end_inference_ms_per_img": round(
                encode_ms_test + test_eval["probe_inference_ms_per_img"], 5
            ),
        }
        save_run_record(
            run_id=run_id,
            member=member,
            config={
                "run_id": run_id,
                "probe_type": "linear",
                "label_fraction": 0.10,
                "n_train_labelled": int(len(idx_10)),
                "ae_run_id": meta["ae_run_id"],
                "latent_dim": latent_dim,
                "standardize_latents": standardize,
                "batch_size": batch_size,
                "max_steps": max_steps,
                "eval_every_steps": eval_every,
                "patience_evals": patience,
                "seed": seed,
                **win_lin_cfg,
            },
            metrics=metrics,
            session_time_sec=res["training_time_sec"],
            peak_gpu_memory_mb=res["peak_gpu_memory_mb"],
            extra={"history": res["history"], "best_checkpoint": str(ckpt_path), "checkpoint_sha256": sha},
            runs_dir=runs_dir,
        )

        seed_results.append(
            {
                "run_id": run_id,
                "seed": seed,
                "val_top1_acc": res["val_top1_acc"],
                "val_macro_f1": res["val_macro_f1"],
                "test_top1_acc": test_eval["top1_acc"],
                "test_macro_f1": test_eval["macro_f1"],
                "training_time_sec": res["training_time_sec"],
            }
        )
        all_trial_rows.append(
            {
                "run_id": run_id,
                "probe_type": "linear",
                "label_fraction": "10%",
                "trial_or_seed": f"seed_{seed}",
                "hidden_dim": "-",
                "dropout": "-",
                "lr": win_lin_cfg["lr"],
                "weight_decay": win_lin_cfg["weight_decay"],
                "val_top1_acc": res["val_top1_acc"],
                "val_macro_f1": res["val_macro_f1"],
                "test_top1_acc": test_eval["top1_acc"],
                "test_macro_f1": test_eval["macro_f1"],
                "best_step": res["best_step"],
                "training_time_sec": res["training_time_sec"],
                "chosen": "10%_SEED",
            }
        )

    # Aggregate 3-seed Mean +/- SD (ddof=1) for Table 1.4
    def _mean_sd(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        ddof = 1 if len(arr) > 1 else 0
        return {"mean": round(float(arr.mean()), 6), "sd": round(float(arr.std(ddof=ddof)), 6)}

    linear_10pct_summary = {
        "seeds": seeds_10,
        "n_train_labelled": int(len(idx_10)),
        "reused_config": win_lin_cfg,
        "val_top1_acc": _mean_sd([r["val_top1_acc"] for r in seed_results]),
        "val_macro_f1": _mean_sd([r["val_macro_f1"] for r in seed_results]),
        "test_top1_acc": _mean_sd([r["test_top1_acc"] for r in seed_results]),
        "test_macro_f1": _mean_sd([r["test_macro_f1"] for r in seed_results]),
        "per_seed": seed_results,
    }

    # Save trial-by-trial CSV (all <=8 trials per model + 3 seeds) and structured JSON summary
    trials_csv = tables_dir / "probes_trials_summary.csv"
    with open(trials_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_trial_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_trial_rows)

    summary = {
        "member": member,
        "encoder_meta": meta,
        "linear_probe_100pct": linear_100,
        "mlp_probe_100pct": mlp_100,
        "linear_probe_10pct_3seeds": linear_10pct_summary,
        "trials_csv": str(trials_csv),
    }
    summary_json = tables_dir / "probes_m1_summary.json"
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Milestone 1 Step 4A: Frozen Encoder Linear & MLP Probes (100% + 10% 3-seed)."
    )
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "probes_m1.json")
    parser.add_argument("--npz", type=Path, default=None, help="Optional override for imagenet10_64x64.npz")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional override for winning AE checkpoint")
    parser.add_argument("--force-recompute-latents", action="store_true")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    summary = run_probe_study(
        config=cfg,
        npz_path=args.npz,
        checkpoint_path=args.checkpoint,
        force_recompute_latents=args.force_recompute_latents,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
