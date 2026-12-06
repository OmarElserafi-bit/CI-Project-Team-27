"""
Automated end-to-end verification tests for the Milestone 1 pipeline:
  - Step 1: Dataset builder determinism, Grayscale/CMYK conversion, corrupt file rejection,
            stratified 90/10 + 10% splits, zero train/val leakage, Table 1.1 & Figure 1.
  - Step 2: Scratch ConvAutoencoder shapes, parameter counts (AE & VAE modes), denoising
            input-only noise, GPU training + checkpoint resume + structured run logging.
  - Step 3: VAL latent encoding, t-SNE/UMAP 2D projections, overlap analysis & Figure 4A.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.autoencoder import ConvAutoencoder, add_gaussian_noise, compute_loss, train_autoencoder
from src.dataset import build_dataset
from src.latent_map import run_latent_map
from src.utils import PROJECT_ROOT, count_parameters


def test_step1_dataset_determinism_and_edge_cases(tmp_path: Path):
    card = PROJECT_ROOT / "configs" / "assignment_card.json"

    npz1 = tmp_path / "run1.npz"
    npz2 = tmp_path / "run2.npz"
    splits1 = tmp_path / "splits1"
    splits2 = tmp_path / "splits2"

    stats1 = build_dataset(
        card_path=card,
        source_mode="synthetic",
        raw_root=None,
        output_npz=npz1,
        splits_dir=splits1,
        table_csv=tmp_path / "table_1_1.csv",
        fig1_path=tmp_path / "fig1.png",
        synthetic_per_class=40,
    )
    build_dataset(
        card_path=card,
        source_mode="synthetic",
        raw_root=None,
        output_npz=npz2,
        splits_dir=splits2,
        table_csv=tmp_path / "table_1_1_b.csv",
        fig1_path=tmp_path / "fig1_b.png",
        synthetic_per_class=40,
    )

    # 1. Exact deterministic reproducibility across repeated runs
    d1, d2 = np.load(npz1), np.load(npz2)
    assert np.array_equal(d1["X_train"], d2["X_train"])
    assert np.array_equal(d1["X_val"], d2["X_val"])
    assert np.array_equal(d1["X_test"], d2["X_test"])
    assert np.array_equal(d1["train_10pct_idx"], d2["train_10pct_idx"])

    # 2. All images are 64x64x3 uint8 RGB
    assert d1["X_train"].shape[1:] == (64, 64, 3)
    assert d1["X_train"].dtype == np.uint8

    # 3. Converted Grayscale/CMYK files and rejected corrupt file logged accurately
    assert stats1["total_converted_to_rgb"] >= 13  # 10 grayscale + 3 CMYK
    assert stats1["total_rejected"] == 1           # 1 intentionally corrupt JPEG
    assert (tmp_path / "table_1_1.csv").exists()
    assert (tmp_path / "fig1.png").exists()

    # 4. Zero overlap between TRAIN and VAL file lists
    tr_files = set(json.loads((splits1 / "train_idx.json").read_text())["files"])
    va_files = set(json.loads((splits1 / "val_idx.json").read_text())["files"])
    assert len(tr_files.intersection(va_files)) == 0

    # 5. Stratified 10% subset contains all 10 classes
    y_10 = d1["y_train"][d1["train_10pct_idx"]]
    assert set(y_10.tolist()) == set(range(10))


def test_step2_conv_autoencoder_and_vae_shapes():
    x = torch.rand(4, 3, 64, 64)

    # Standard Convolutional Autoencoder
    ae = ConvAutoencoder(latent_dim=64, channels=(32, 64, 128), is_vae=False)
    x_hat, z, logvar = ae(x)
    assert x_hat.shape == (4, 3, 64, 64)
    assert z.shape == (4, 64)
    assert logvar is None
    assert 0.0 <= float(x_hat.detach().min()) and float(x_hat.detach().max()) <= 1.0
    params = count_parameters(ae)["total"]
    assert 1_200_000 < params < 1_300_000

    # Denoising noise stays in [0, 1] and differs from clean input
    x_noisy = add_gaussian_noise(x, sigma=0.1)
    assert 0.0 <= float(x_noisy.min()) and float(x_noisy.max()) <= 1.0
    assert not torch.allclose(x, x_noisy)

    # Variational Autoencoder mode
    vae = ConvAutoencoder(latent_dim=64, channels=(32, 64, 128), is_vae=True)
    x_hat_v, mu, lv = vae(x)
    assert x_hat_v.shape == (4, 3, 64, 64)
    assert mu.shape == (4, 64) and lv is not None and lv.shape == (4, 64)
    loss, recon, kl = compute_loss(x, x_hat_v, mu, lv, beta=1.0, is_vae=True)
    assert float(loss.detach()) > float(recon.detach()) and float(kl.detach()) >= 0.0


def test_end_to_end_gpu_train_resume_and_latent_map(tmp_path: Path):
    card = PROJECT_ROOT / "configs" / "assignment_card.json"
    npz_path = tmp_path / "mini.npz"
    build_dataset(
        card_path=card,
        source_mode="synthetic",
        raw_root=None,
        output_npz=npz_path,
        splits_dir=tmp_path / "splits",
        table_csv=tmp_path / "table_1_1.csv",
        fig1_path=tmp_path / "fig1.png",
        synthetic_per_class=40,
    )

    cfg = {
        "run_id": "test_ae_smoke",
        "member": "Omar",
        "is_vae": False,
        "latent_dim": 64,
        "channels": [32, 64, 128],
        "denoising": False,
        "epochs": 2,
        "batch_size": 64,
        "learning_rate": 1e-3,
        "seed": 42,
    }
    ckpt_dir = tmp_path / "ckpts"
    runs_dir = tmp_path / "runs"
    ckpt_csv = tmp_path / "checkpoints.csv"

    res1 = train_autoencoder(
        cfg,
        npz_path=npz_path,
        checkpoint_dir=ckpt_dir,
        resume=False,
        save_figures=False,
        runs_dir=runs_dir,
        checkpoints_csv=ckpt_csv,
    )
    assert res1["metrics"]["val_recon_mse"] > 0.0
    assert (runs_dir / "test_ae_smoke.json").exists()
    assert ckpt_csv.exists()

    # Resume training for 1 additional epoch
    cfg["epochs"] = 3
    res2 = train_autoencoder(
        cfg,
        npz_path=npz_path,
        checkpoint_dir=ckpt_dir,
        resume=True,
        save_figures=False,
        runs_dir=runs_dir,
        checkpoints_csv=ckpt_csv,
    )
    assert res2["metrics"]["best_epoch"] <= 3

    # Step 3: Latent map & overlap analysis
    map_summary = run_latent_map(
        checkpoint_path=ckpt_dir / "test_ae_smoke_best.pt",
        npz_path=npz_path,
        out_map_png=tmp_path / "fig4a_map.png",
        out_overlap_png=tmp_path / "fig4a_overlap.png",
        out_summary_json=tmp_path / "overlap.json",
    )
    assert map_summary["latent_dim"] == 64
    assert (tmp_path / "fig4a_map.png").exists()
    assert (tmp_path / "overlap.json").exists()
