"""
Automated unit and smoke tests for Hazem's Milestone 1 & Milestone 2 pipelines.
Uses synthetic (3, 64, 64) tensors so tests run without the 166 MB .npz archive.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.autoencoder import ConvDecoder, ConvEncoder
from src.classifiers_end2end import (
    EncoderClassifier,
    load_base_encoder_from_checkpoint,
    train_step_based,
)
from src.m2_vaegan import (
    DCGANDiscriminator,
    PatchDiscriminator,
    evaluate_frozen_linear_probe,
    find_nearest_train_images,
    fit_gaussian,
    generate_prior_samples,
    sample_from_gaussian,
    train_vaegan,
)
from src.utils import PROJECT_ROOT


def _make_synthetic_loaders(n_train: int = 16, n_val: int = 8, batch_size: int = 8):
    torch.manual_seed(0)
    x_tr = torch.rand(n_train, 3, 64, 64)
    y_tr = torch.arange(n_train) % 10
    x_va = torch.rand(n_val, 3, 64, 64)
    y_va = torch.arange(n_val) % 10
    tr_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(TensorDataset(x_va, y_va), batch_size=batch_size, shuffle=False)
    return tr_loader, va_loader


def test_encoder_classifier_parity_and_init():
    base = ConvEncoder(latent_dim=64, channels=(32, 64, 128), is_vae=False)
    for head_type in ("linear", "mlp"):
        c2 = EncoderClassifier(base, latent_dim=64, head_type=head_type, from_scratch=False)
        c3 = EncoderClassifier(base, latent_dim=64, head_type=head_type, from_scratch=True)

        p2 = sum(p.numel() for p in c2.parameters())
        p3 = sum(p.numel() for p in c3.parameters())
        assert p2 == p3

        # Classifier 2 keeps base encoder weights; Classifier 3 resets them
        assert torch.allclose(c2.encoder.fc_mu.weight, base.fc_mu.weight)
        assert not torch.allclose(c3.encoder.fc_mu.weight, base.fc_mu.weight)

        assert all(p.requires_grad for p in c2.encoder.parameters())
        assert all(p.requires_grad for p in c3.encoder.parameters())

        x = torch.rand(4, 3, 64, 64)
        assert c2(x).shape == (4, 10)
        assert c3(x).shape == (4, 10)


def test_load_winning_autoencoder_checkpoint():
    ckpt_path = PROJECT_ROOT / "checkpoints" / "ae_run3_latent256_best.pt"
    if not ckpt_path.exists():
        return
    enc, cfg = load_base_encoder_from_checkpoint(ckpt_path, device="cpu")
    assert enc.latent_dim == 256
    assert int(cfg["latent_dim"]) == 256


def test_train_step_based_smoke(tmp_path: Path):
    tr_loader, va_loader = _make_synthetic_loaders()
    base = ConvEncoder(latent_dim=32, channels=(16, 32, 64), is_vae=False)
    model = EncoderClassifier(base, latent_dim=32, head_type="mlp", from_scratch=True)

    cfg = {
        "model_name": "c3_smoke",
        "seed": 42,
        "max_steps": 4,
        "eval_every_steps": 2,
        "patience": 5,
        "lr_encoder": 1e-3,
        "lr_head": 1e-3,
        "weight_decay": 1e-4,
    }
    res = train_step_based(
        model=model,
        train_loader=tr_loader,
        val_loader=va_loader,
        test_loader=va_loader,
        run_id="smoke_c3",
        config=cfg,
        ckpt_dir=tmp_path / "ckpts",
        runs_dir=tmp_path / "runs",
        register_ckpt=True,
        csv_path=tmp_path / "checkpoints.csv",
    )
    assert res["checkpoint_path"].exists()
    assert (tmp_path / "runs" / "smoke_c3.json").exists()
    assert (tmp_path / "checkpoints.csv").exists()
    rec = json.loads((tmp_path / "runs" / "smoke_c3.json").read_text(encoding="utf-8"))
    assert rec["member"] == "Hazem"
    assert rec["metrics"]["steps_completed"] == 4
    assert "test_top1_acc" in rec["metrics"]


def test_vaegan_and_probe_smoke(tmp_path: Path):
    tr_loader, va_loader = _make_synthetic_loaders()
    disc = PatchDiscriminator(base_channels=16, use_spectral_norm=True)
    logits, feats = disc(torch.rand(4, 3, 64, 64))
    assert logits.shape[0] == 4
    assert len(feats) == 3

    cfg = {
        "model_type": "vaegan_scratch",
        "latent_dim": 16,
        "channels": [16, 32, 64],
        "epochs": 2,
        "batch_size": 8,
        "lr_g": 2e-4,
        "lr_d": 2e-4,
        "beta": 1.0,
        "kl_warmup_epochs": 1,
        "lambda_pixel": 10.0,
        "lambda_feat": 1.0,
        "lambda_adv": 0.1,
        "seed": 42,
    }
    res = train_vaegan(
        train_loader=tr_loader,
        val_loader=va_loader,
        run_id="smoke_vaegan",
        config=cfg,
        ckpt_dir=tmp_path / "ckpts",
        runs_dir=tmp_path / "runs",
        fig_dir=tmp_path / "figs",
        register_ckpt=True,
        csv_path=tmp_path / "checkpoints.csv",
    )
    assert res["checkpoint_path"].exists()
    assert (tmp_path / "figs" / "fig_m2_smoke_vaegan_losses.png").exists()

    enc = ConvEncoder(latent_dim=16, channels=(16, 32, 64), is_vae=True)
    probe_res = evaluate_frozen_linear_probe(enc, tr_loader, va_loader, va_loader, epochs=5)
    assert 0.0 <= probe_res["val_top1_acc"] <= 1.0
    assert 0.0 <= probe_res["test_macro_f1"] <= 1.0

    dec = ConvDecoder(latent_dim=16, channels=(16, 32, 64))
    samples = generate_prior_samples(dec, latent_dim=16, num_samples=6, seed=42)
    assert samples.shape == (6, 64, 64, 3)


def test_dcgan_discriminator_and_gaussian_helpers():
    import numpy as np

    disc = DCGANDiscriminator(base_channels=64, use_spectral_norm=True, use_batchnorm=False)
    n_params = sum(p.numel() for p in disc.parameters())
    assert 2_700_000 < n_params < 2_800_000  # ~2.76M scratch params

    logits, feats = disc(torch.rand(4, 3, 64, 64))
    assert logits.shape == (4, 1)
    assert len(feats) == 3

    rng = np.random.default_rng(42)
    codes = rng.standard_normal((40, 16))
    mean, cov = fit_gaussian(codes, cov_type="shrinkage")
    assert mean.shape == (16,)
    assert cov.shape == (16, 16)
    drawn = sample_from_gaussian(mean, cov, num_samples=12, seed=42)
    assert drawn.shape == (12, 16)

    gen = rng.integers(0, 256, size=(4, 64, 64, 3), dtype=np.uint8)
    tr = rng.integers(0, 256, size=(10, 64, 64, 3), dtype=np.uint8)
    nn_res = find_nearest_train_images(gen, tr, num_query=3)
    assert len(nn_res) == 3
    assert all(0.0 <= r["pixel_rmse"] <= 1.0 for r in nn_res)


def test_deterministic_aegan_smoke(tmp_path: Path):
    tr_loader, va_loader = _make_synthetic_loaders()
    cfg = {
        "model_type": "aegan_run3_scratch",
        "is_vae": False,
        "disc_type": "dcgan",
        "latent_dim": 32,
        "channels": [16, 32, 64],
        "epochs": 2,
        "batch_size": 8,
        "lr_g": 2e-4,
        "lr_d": 1e-4,
        "beta": 0.0,
        "kl_warmup_epochs": 0,
        "lambda_pixel": 10.0,
        "lambda_feat": 1.0,
        "lambda_adv": 0.05,
        "seed": 42,
    }
    res = train_vaegan(
        train_loader=tr_loader,
        val_loader=va_loader,
        run_id="smoke_aegan",
        config=cfg,
        ckpt_dir=tmp_path / "ckpts",
        runs_dir=tmp_path / "runs",
        fig_dir=tmp_path / "figs",
        register_ckpt=True,
        csv_path=tmp_path / "checkpoints.csv",
    )
    assert res["checkpoint_path"].exists()
    rec = json.loads((tmp_path / "runs" / "smoke_aegan.json").read_text(encoding="utf-8"))
    assert rec["config"]["is_vae"] is False
    assert rec["config"]["beta"] == 0.0
    assert (tmp_path / "figs" / "fig_m2_smoke_aegan_losses.png").exists()
