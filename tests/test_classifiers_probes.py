"""
Unit tests for Milestone 1 Step 4A: Frozen Encoder Probes (src/classifiers_probes.py).
Uses small synthetic tensors/archives so tests run fast on CPU without the real ImageNet .npz.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.autoencoder import ConvAutoencoder
from src.classifiers_probes import (
    LinearProbe,
    MLPProbe,
    load_frozen_autoencoder,
    run_probe_study,
    standardize_latents_train_only,
    train_probe_by_steps,
)
from src.utils import count_parameters


def test_probe_shapes_and_parameter_counts():
    lin = LinearProbe(latent_dim=256, num_classes=10)
    mlp = MLPProbe(latent_dim=256, hidden_dim=128, dropout=0.2, num_classes=10)

    z = torch.randn(16, 256)
    assert lin(z).shape == (16, 10)
    assert mlp(z).shape == (16, 10)

    assert count_parameters(lin)["trainable"] == 256 * 10 + 10
    assert count_parameters(mlp)["trainable"] == (256 * 128 + 128) + (128 * 10 + 10)


def test_standardize_latents_train_only_no_leakage():
    rng = torch.Generator().manual_seed(0)
    Z_tr = torch.randn(100, 16, generator=rng) * 3.0 + 5.0
    Z_va = torch.randn(30, 16, generator=rng) * 10.0 - 20.0
    Z_te = torch.randn(20, 16, generator=rng) * 0.5 + 100.0

    Z_tr_s, Z_va_s, Z_te_s, mean, std = standardize_latents_train_only(Z_tr, Z_va, Z_te)
    assert torch.allclose(Z_tr_s.mean(dim=0), torch.zeros(16), atol=1e-5)
    assert torch.allclose(Z_tr_s.std(dim=0, unbiased=False), torch.ones(16), atol=1e-4)
    # VAL and TEST must be transformed with TRAIN stats (not their own mean=0)
    assert not torch.allclose(Z_va_s.mean(dim=0), torch.zeros(16), atol=0.5)
    assert not torch.allclose(Z_te_s.mean(dim=0), torch.zeros(16), atol=1.0)
    assert mean.shape == (16,) and std.shape == (16,)


def test_step_trainer_counts_steps_and_learns_separable_data():
    torch.manual_seed(42)
    n_per_class = 20
    latent_dim = 16
    num_classes = 10
    centers = torch.eye(num_classes, latent_dim) * 4.0

    Z_tr = torch.cat([centers[c].unsqueeze(0) + 0.25 * torch.randn(n_per_class, latent_dim) for c in range(num_classes)])
    y_tr = torch.cat([torch.full((n_per_class,), c, dtype=torch.long) for c in range(num_classes)])
    Z_va = torch.cat([centers[c].unsqueeze(0) + 0.25 * torch.randn(5, latent_dim) for c in range(num_classes)])
    y_va = torch.cat([torch.full((5,), c, dtype=torch.long) for c in range(num_classes)])

    model = LinearProbe(latent_dim=latent_dim, num_classes=num_classes)
    res = train_probe_by_steps(
        model=model,
        Z_train=Z_tr,
        y_train=y_tr,
        Z_val=Z_va,
        y_val=y_va,
        lr=1e-2,
        weight_decay=0.0,
        batch_size=32,
        max_steps=60,
        eval_every_steps=20,
        patience_evals=5,
        seed=42,
        device=torch.device("cpu"),
    )
    assert res["total_steps"] <= 60
    assert res["val_top1_acc"] >= 0.90
    assert res["val_macro_f1"] >= 0.90


def test_end_to_end_probe_study_smoke(tmp_path: Path):
    # 1. Create a tiny synthetic .npz archive matching Team T27 schema
    rng = np.random.default_rng(42)
    X_train = rng.integers(0, 256, size=(100, 64, 64, 3), dtype=np.uint8)
    y_train = np.repeat(np.arange(10, dtype=np.int64), 10)
    X_val = rng.integers(0, 256, size=(20, 64, 64, 3), dtype=np.uint8)
    y_val = np.repeat(np.arange(10, dtype=np.int64), 2)
    X_test = rng.integers(0, 256, size=(20, 64, 64, 3), dtype=np.uint8)
    y_test = np.repeat(np.arange(10, dtype=np.int64), 2)
    train_10pct_idx = np.arange(0, 100, 10, dtype=np.int64)  # 1 per class = 10%

    npz_path = tmp_path / "tiny_imagenet10.npz"
    np.savez(
        npz_path,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        train_10pct_idx=train_10pct_idx,
        class_names=np.array([f"cls_{i}" for i in range(10)]),
        wnids=np.array([f"n0000000{i}" for i in range(10)]),
    )

    # 2. Save a tiny ConvAutoencoder checkpoint
    ae_cfg = {"run_id": "ae_tiny", "latent_dim": 16, "channels": [8, 16, 32], "is_vae": False}
    ae = ConvAutoencoder(latent_dim=16, channels=(8, 16, 32), is_vae=False)
    ae_ckpt = tmp_path / "ae_tiny_best.pt"
    torch.save({"run_id": "ae_tiny", "epoch": 0, "config": ae_cfg, "model_state_dict": ae.state_dict()}, ae_ckpt)

    # Verify frozen loading locks all weights
    frozen_ae, _ = load_frozen_autoencoder(ae_ckpt, torch.device("cpu"))
    assert all(not p.requires_grad for p in frozen_ae.parameters())

    # 3. Run probe study with 2 linear trials, 2 MLP trials, 3 seeds at 10%
    probe_cfg = {
        "member": "Moaz",
        "milestone": "M1",
        "encoder_checkpoint": str(ae_ckpt),
        "npz_path": str(npz_path),
        "splits_10pct_json": str(tmp_path / "missing_fallback_to_npz.json"),
        "latent_cache_dir": str(tmp_path / "latents"),
        "standardize_latents": True,
        "num_classes": 10,
        "batch_size": 16,
        "max_steps": 20,
        "eval_every_steps": 10,
        "patience_evals": 3,
        "seed_100pct": 42,
        "seeds_10pct": [42, 123, 999],
        "linear_trials": [
            {"trial_id": 1, "lr": 1e-3, "weight_decay": 0.0, "optimizer": "adamw"},
            {"trial_id": 2, "lr": 1e-2, "weight_decay": 1e-3, "optimizer": "adamw"},
        ],
        "mlp_trials": [
            {"trial_id": 1, "hidden_dim": 32, "dropout": 0.1, "lr": 1e-3, "weight_decay": 0.0, "optimizer": "adamw"},
            {"trial_id": 2, "hidden_dim": 64, "dropout": 0.2, "lr": 3e-3, "weight_decay": 1e-3, "optimizer": "adamw"},
        ],
    }

    runs_dir = tmp_path / "runs"
    ckpts_csv = tmp_path / "checkpoints.csv"
    tables_dir = tmp_path / "tables"
    ckpt_out = tmp_path / "checkpoints"

    summary = run_probe_study(
        config=probe_cfg,
        npz_path=npz_path,
        checkpoint_path=ae_ckpt,
        cache_dir=tmp_path / "latents",
        checkpoint_out_dir=ckpt_out,
        runs_dir=runs_dir,
        checkpoints_csv=ckpts_csv,
        tables_dir=tables_dir,
    )

    assert "linear_probe_100pct" in summary
    assert "mlp_probe_100pct" in summary
    assert len(summary["linear_probe_10pct_3seeds"]["per_seed"]) == 3
    assert (tables_dir / "probes_trials_summary.csv").exists()
    assert (tables_dir / "probes_m1_summary.json").exists()
    assert ckpts_csv.exists()
    # 2 linear trials + 1 linear best + 2 mlp trials + 1 mlp best + 3 seeds = 9 JSON run records
    assert len(list(runs_dir.glob("*.json"))) == 9
