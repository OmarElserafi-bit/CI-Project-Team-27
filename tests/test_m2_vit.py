"""
Unit tests for Youssef's Milestone 2 Step 1 deliverable (`SmallViT64`):
  1. SmallViT64 architecture (shape, ~2.72M params, random init, gradient flow, diagram)
  2. StepTrainer integration smoke test (run JSON + checkpoint saved cleanly)
  3. Optimiser study factory registration (`build_classifier_by_name("vit")`)
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.m2_optimiser_study import build_classifier_by_name
from src.m2_vit import SmallViT64, build_vit_optimizer_and_scheduler, plot_vit_architecture_diagram
from src.step_trainer_harness import train_by_steps
from src.utils import count_parameters


def test_small_vit64_shape_param_count_and_diagram(tmp_path: Path):
    model = SmallViT64(num_classes=10, dropout=0.1)
    x = torch.randn(4, 3, 64, 64)
    logits = model(x)
    assert logits.shape == (4, 10)

    params = count_parameters(model)
    assert params["total"] == params["trainable"]
    assert 2_600_000 <= params["total"] <= 2_850_000

    # Verify gradients flow all the way to patch embedding and positional embeddings
    loss = logits.sum()
    loss.backward()
    assert model.patch_embed.proj.weight.grad is not None
    assert torch.isfinite(model.patch_embed.proj.weight.grad).all()
    assert model.pos_embed.grad is not None
    assert torch.isfinite(model.pos_embed.grad).all()

    diag_path = tmp_path / "vit_arch.png"
    plot_vit_architecture_diagram(diag_path, model)
    assert diag_path.exists() and diag_path.stat().st_size > 10_000


def test_small_vit64_step_trainer_integration(tmp_path: Path):
    torch.manual_seed(0)
    x_tr = torch.randn(32, 3, 64, 64)
    y_tr = torch.randint(0, 10, (32,))
    x_va = torch.randn(16, 3, 64, 64)
    y_va = torch.randint(0, 10, (16,))

    tr_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=8, shuffle=True)
    va_loader = DataLoader(TensorDataset(x_va, y_va), batch_size=8, shuffle=False)

    model = SmallViT64(
        num_classes=10,
        embed_dim=48,
        depth=2,
        num_heads=3,
        mlp_ratio=2.0,
        dropout=0.1,
    )
    opt, sched = build_vit_optimizer_and_scheduler(
        model,
        {"optimizer": "adamw", "lr": 1e-3, "weight_decay": 0.05, "warmup_steps": 2, "scheduler": "warmup_cosine"},
        max_steps=6,
    )

    res = train_by_steps(
        model=model,
        train_loader=tr_loader,
        val_loader=va_loader,
        optimizer=opt,
        scheduler=sched,
        max_steps=6,
        eval_every_steps=3,
        patience_evals=5,
        seed=42,
        run_id="test_m2_vit_smoke",
        member="Youssef",
        milestone="M2",
        model_name="SmallViT64_tiny",
        ckpt_dir=tmp_path / "ckpts",
        runs_dir=tmp_path / "runs",
        register_ckpt=False,
        device="cpu",
    )
    assert res["metrics"]["steps_completed"] == 6
    assert (tmp_path / "runs" / "test_m2_vit_smoke.json").exists()
    assert (tmp_path / "ckpts" / "test_m2_vit_smoke_best.pt").exists()


def test_vit_registered_in_optimiser_study_factory():
    model = build_classifier_by_name("vit", dropout=0.1, num_classes=10)
    assert isinstance(model, SmallViT64)
    out = model(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 10)
