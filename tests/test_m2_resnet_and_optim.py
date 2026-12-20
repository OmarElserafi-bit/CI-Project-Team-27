"""
Unit tests for Omar's Milestone 2 deliverables:
  1. SmallResNet64 architecture (shape, ~2.8M params, random init, forward/backward, StepTrainer fit)
  2. ScratchAdamW update rule (exact numerical equivalence to torch.optim.AdamW step by step)
  3. Step 2 Optimiser Study utilities (5-optimiser factory & steps_to_90pct computation)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.m2_optim_scratch import ScratchAdamW, verify_scratch_adamw_matches_pytorch
from src.m2_optimiser_study import OPTIMISER_SPECS, build_optimiser, compute_steps_to_90pct
from src.m2_resnet import SmallResNet64, plot_resnet_architecture_diagram
from src.step_trainer_harness import train_by_steps
from src.utils import count_parameters


def test_small_resnet64_shape_and_param_count(tmp_path: Path):
    model = SmallResNet64(num_classes=10, dropout=0.1)
    x = torch.randn(4, 3, 64, 64)
    logits = model(x)
    assert logits.shape == (4, 10)

    params = count_parameters(model)
    assert params["total"] == params["trainable"]
    # Slide 7 specifies ~2.8M weights for the 18-layer 64x64 ResNet
    assert 2_700_000 <= params["total"] <= 2_900_000

    # Verify gradients flow cleanly to the earliest stem layer (skip-connection sanity check)
    loss = logits.sum()
    loss.backward()
    assert model.stem[0].weight.grad is not None
    assert torch.isfinite(model.stem[0].weight.grad).all()

    # Verify architecture block diagram renders cleanly
    diag_path = tmp_path / "arch.png"
    plot_resnet_architecture_diagram(diag_path, model)
    assert diag_path.exists() and diag_path.stat().st_size > 10_000


def test_small_resnet64_step_trainer_integration(tmp_path: Path):
    torch.manual_seed(0)
    x_tr = torch.randn(32, 3, 64, 64)
    y_tr = torch.randint(0, 10, (32,))
    x_va = torch.randn(16, 3, 64, 64)
    y_va = torch.randint(0, 10, (16,))

    tr_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=8, shuffle=True)
    va_loader = DataLoader(TensorDataset(x_va, y_va), batch_size=8, shuffle=False)

    model = SmallResNet64(num_classes=10, channels=(8, 16, 32, 64), dropout=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    res = train_by_steps(
        model=model,
        train_loader=tr_loader,
        val_loader=va_loader,
        optimizer=opt,
        max_steps=6,
        eval_every_steps=3,
        patience_evals=5,
        seed=42,
        run_id="test_m2_resnet_smoke",
        member="Omar",
        milestone="M2",
        model_name="SmallResNet64_tiny",
        ckpt_dir=tmp_path / "ckpts",
        runs_dir=tmp_path / "runs",
        register_ckpt=False,
        device="cpu",
    )
    assert res["metrics"]["steps_completed"] == 6
    assert (tmp_path / "runs" / "test_m2_resnet_smoke.json").exists()
    assert (tmp_path / "ckpts" / "test_m2_resnet_smoke_best.pt").exists()


def test_scratch_adamw_matches_pytorch_step_by_step(tmp_path: Path):
    csv_out = tmp_path / "adamw_match.csv"
    fig_out = tmp_path / "adamw_match.png"
    res = verify_scratch_adamw_matches_pytorch(
        steps=60,
        lr=0.05,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
        seed=42,
        save_csv=csv_out,
        save_fig=fig_out,
    )
    assert res["passed"] is True
    assert res["max_diff_overall"] < 1e-6
    assert abs(res["final_loss_lib"] - res["final_loss_own"]) < 1e-6
    assert csv_out.exists()
    assert fig_out.exists() and fig_out.stat().st_size > 10_000


def test_optimiser_study_factory_and_steps_to_90pct():
    tiny = torch.nn.Linear(16, 10)
    for opt_key in OPTIMISER_SPECS:
        opt = build_optimiser(opt_key, tiny.parameters(), lr=1e-3)
        assert isinstance(opt, torch.optim.Optimizer)

    fake_history = [
        {"step": 91, "val_top1_acc": 0.40},
        {"step": 182, "val_top1_acc": 0.65},
        {"step": 273, "val_top1_acc": 0.72},  # 90% of 0.80 = 0.72 -> reached here!
        {"step": 364, "val_top1_acc": 0.80},
    ]
    assert compute_steps_to_90pct(fake_history) == 273
