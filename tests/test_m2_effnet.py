"""
Unit tests for Moaz's Milestone 2 deliverables:
  1. MBConvBlock exact inverted-residual parameter savings & skip-connection behaviour
  2. SmallEfficientNet64 architecture (shape, ~0.79M compact params, random init, gradient flow, diagram)
  3. StepTrainer & m2_optimiser_study factory integration (`build_classifier_by_name('effnet')`)
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.m2_effnet import MBConvBlock, SmallEfficientNet64, plot_effnet_architecture_diagram
from src.m2_optimiser_study import build_classifier_by_name
from src.step_trainer_harness import train_by_steps
from src.utils import count_parameters


def test_mbconv_block_exact_weight_savings_and_skip():
    # Exact 24 -> 144 -> 24 inverted residual block:
    # Conv weights = 24*144 (3,456) + 3*3*144 (1,296) + 144*24 (3,456) = 8,208
    blk = MBConvBlock(in_channels=24, out_channels=24, stride=1, expand_ratio=6)
    assert blk.use_res_connect is True
    conv_weights = sum(m.weight.numel() for m in blk.modules() if isinstance(m, torch.nn.Conv2d))
    assert conv_weights == 8_208

    x = torch.randn(2, 24, 32, 32)
    y = blk(x)
    assert y.shape == (2, 24, 32, 32)

    # Stride-2 block disables skip connection and halves spatial dimensions
    blk_s2 = MBConvBlock(in_channels=24, out_channels=48, stride=2, expand_ratio=6)
    assert blk_s2.use_res_connect is False
    assert blk_s2(x).shape == (2, 48, 16, 16)


def test_small_efficientnet64_shape_param_count_and_diagram(tmp_path: Path):
    model = SmallEfficientNet64(num_classes=10, dropout=0.1)
    x = torch.randn(4, 3, 64, 64)
    logits = model(x)
    assert logits.shape == (4, 10)

    params = count_parameters(model)
    assert params["total"] == params["trainable"]
    # Compact efficient network (< 1.1M params, >3x smaller than 2.80M SmallResNet64)
    assert 600_000 <= params["total"] <= 1_100_000

    loss = logits.sum()
    loss.backward()
    assert model.stem[0].weight.grad is not None
    assert torch.isfinite(model.stem[0].weight.grad).all()

    diag_path = tmp_path / "effnet_arch.png"
    plot_effnet_architecture_diagram(diag_path, model)
    assert diag_path.exists() and diag_path.stat().st_size > 10_000

    # Verify registered in Step 2 optimiser study factory
    via_factory = build_classifier_by_name("effnet", dropout=0.1, num_classes=10)
    assert isinstance(via_factory, SmallEfficientNet64)


def test_small_efficientnet64_step_trainer_smoke(tmp_path: Path):
    torch.manual_seed(0)
    x_tr = torch.randn(32, 3, 64, 64)
    y_tr = torch.randint(0, 10, (32,))
    x_va = torch.randn(16, 3, 64, 64)
    y_va = torch.randint(0, 10, (16,))

    tr_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=8, shuffle=True)
    va_loader = DataLoader(TensorDataset(x_va, y_va), batch_size=8, shuffle=False)

    tiny_specs = ((16, 1, 1, 1), (24, 1, 2, 2), (32, 1, 2, 2), (48, 1, 2, 2))
    model = SmallEfficientNet64(
        num_classes=10,
        stem_channels=16,
        head_channels=64,
        stage_specs=tiny_specs,
        dropout=0.1,
    )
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
        run_id="test_m2_effnet_smoke",
        member="Moaz",
        milestone="M2",
        model_name="SmallEfficientNet64_tiny",
        ckpt_dir=tmp_path / "ckpts",
        runs_dir=tmp_path / "runs",
        register_ckpt=False,
        device="cpu",
    )
    assert res["metrics"]["steps_completed"] == 6
    assert (tmp_path / "runs" / "test_m2_effnet_smoke.json").exists()
    assert (tmp_path / "ckpts" / "test_m2_effnet_smoke_best.pt").exists()
