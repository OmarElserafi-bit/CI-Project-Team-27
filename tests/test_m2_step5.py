"""
Unit tests for Youssef's Milestone 2 Step 5 deliverable (`src/m2_step5_synthetic.py`):
  1. Strict 10%-label-only class-conditional generation (balanced per class, uint8 RGB, valid shape)
  2. InMemoryRGBDataset transform pipeline compatibility
  3. Figure 8 plotting smoke test
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.autoencoder import ConvAutoencoder
from src.m2_step5_synthetic import (
    InMemoryRGBDataset,
    build_step5_optimizer,
    compute_stat_summary,
    generate_balanced_synthetic_from_10pct,
    plot_step5_usefulness,
)
from src.step_trainer_harness import build_fair_image_transforms


def test_in_memory_rgb_dataset_with_fair_transforms():
    imgs = np.random.randint(0, 256, size=(8, 64, 64, 3), dtype=np.uint8)
    lbls = np.arange(8, dtype=np.int64)
    train_tf, eval_tf = build_fair_image_transforms([0.5, 0.5, 0.5], [0.25, 0.25, 0.25])
    ds = InMemoryRGBDataset(imgs, lbls, transform=train_tf)
    x, y = ds[0]
    assert x.shape == (3, 64, 64)
    assert y == 0
    assert torch.isfinite(x).all()


def test_generate_balanced_synthetic_uses_10pct_only(tmp_path: Path):
    # Create a tiny synthetic NPZ with 20 train images (2/class) and 10 train_10pct indices (1/class... use 20 train_10pct = 2/class for cov)
    rng = np.random.default_rng(0)
    n_train = 60
    train_imgs = rng.integers(0, 256, size=(n_train, 64, 64, 3), dtype=np.uint8)
    train_lbls = np.repeat(np.arange(10, dtype=np.int64), 6)
    # 10pct split has 3 per class (30 total)
    idx_10 = np.concatenate([np.arange(c * 6, c * 6 + 3) for c in range(10)])

    npz_path = tmp_path / "tiny.npz"
    np.savez(
        npz_path,
        X_train=train_imgs,
        y_train=train_lbls,
        X_val=train_imgs[:10],
        y_val=train_lbls[:10],
        X_test=train_imgs[:10],
        y_test=train_lbls[:10],
        train_10pct_idx=idx_10,
        class_names=np.array([f"c{i}" for i in range(10)]),
    )

    ae = ConvAutoencoder(latent_dim=16, channels=(8, 16, 32), is_vae=False)
    ckpt_path = tmp_path / "tiny_ae.pt"
    torch.save(
        {
            "config": {"latent_dim": 16, "channels": [8, 16, 32], "is_vae": False},
            "model_state_dict": ae.state_dict(),
        },
        ckpt_path,
    )

    syn_imgs, syn_lbls, meta = generate_balanced_synthetic_from_10pct(
        ae_ckpt=ckpt_path,
        npz_path=npz_path,
        seed=42,
        class_cov="ledoit",
        device="cpu",
    )
    assert syn_imgs.shape == (30, 64, 64, 3)
    assert syn_imgs.dtype == np.uint8
    assert syn_lbls.shape == (30,)
    assert meta["fitted_split"] == "train_10pct_only"
    assert meta["num_generated"] == 30
    for c in range(10):
        assert int((syn_lbls == c).sum()) == 3


def test_step5_optimizer_and_figure8_smoke(tmp_path: Path):
    m = torch.nn.Linear(8, 10)
    opt, kw = build_step5_optimizer("sgd_nesterov", m.parameters(), lr=0.05)
    assert isinstance(opt, torch.optim.SGD)
    assert kw["nesterov"] is True

    r0 = [
        {"val_macro_f1": 0.60, "test_macro_f1": 0.58, "history": [{"step": 91, "val_macro_f1": 0.4}, {"step": 182, "val_macro_f1": 0.60}]},
        {"val_macro_f1": 0.62, "test_macro_f1": 0.60, "history": [{"step": 91, "val_macro_f1": 0.42}, {"step": 182, "val_macro_f1": 0.62}]},
        {"val_macro_f1": 0.61, "test_macro_f1": 0.59, "history": [{"step": 91, "val_macro_f1": 0.41}, {"step": 182, "val_macro_f1": 0.61}]},
    ]
    r1 = [
        {"val_macro_f1": 0.57, "test_macro_f1": 0.55, "history": [{"step": 91, "val_macro_f1": 0.38}, {"step": 182, "val_macro_f1": 0.57}]},
        {"val_macro_f1": 0.59, "test_macro_f1": 0.56, "history": [{"step": 91, "val_macro_f1": 0.39}, {"step": 182, "val_macro_f1": 0.59}]},
        {"val_macro_f1": 0.58, "test_macro_f1": 0.57, "history": [{"step": 91, "val_macro_f1": 0.37}, {"step": 182, "val_macro_f1": 0.58}]},
    ]
    vs = compute_stat_summary([r["val_macro_f1"] for r in r1], [r["val_macro_f1"] for r in r0])
    ts = compute_stat_summary([r["test_macro_f1"] for r in r1], [r["test_macro_f1"] for r in r0])
    fig_path = tmp_path / "fig8.png"
    plot_step5_usefulness(fig_path, r0, r1, vs, ts, arch_label="SmallEfficientNet64")
    assert fig_path.exists() and fig_path.stat().st_size > 10_000
