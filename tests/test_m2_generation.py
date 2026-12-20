"""Tests for src/m2_generation.py (Milestone 2, Step 3): Gaussian fitting, sampling, decoding, classifier agreement."""
import numpy as np
import torch

from src.autoencoder import ConvAutoencoder
from src.m2_generation import classifier_agreement, decode, fit_gaussian, nearest_train, sample_gaussian


def _codes(n=600, d=8, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((d, d))
    return rng.standard_normal((n, d)) @ A + 3.0            # mean far from 0, correlated, spread far from 1


def test_fitted_gaussian_matches_data_mean_and_covariance():
    z = _codes()
    mu, L = fit_gaussian(z, "full")
    assert np.allclose(mu, z.mean(0))
    assert np.allclose(L @ L.T, np.cov(z, rowvar=False), atol=1e-3)         # Sigma = L L^T


def test_samples_follow_the_fitted_gaussian_not_N0I():
    z = _codes(n=1000)
    mu, L = fit_gaussian(z, "full")
    s = sample_gaussian(mu, L, 20000, np.random.default_rng(1))
    assert np.allclose(s.mean(0), z.mean(0), atol=0.2)
    assert np.allclose(np.cov(s, rowvar=False), np.cov(z, rowvar=False), atol=0.8)
    assert abs(s.mean()) > 1.0                                              # N(0, I) samples would be centred on 0


def test_diag_and_ledoit_covariances_are_valid():
    z = _codes(n=60, d=20)                                                  # few codes per dimension, like a class at d=256
    for kind in ("diag", "ledoit"):
        mu, L = fit_gaussian(z, kind)
        assert L.shape == (20, 20) and np.isfinite(L).all()
        assert np.allclose(L, np.tril(L))                                   # lower triangular (Cholesky)


def test_decode_shape_and_range():
    model = ConvAutoencoder(latent_dim=16).eval()
    imgs = decode(model, np.random.default_rng(0).standard_normal((5, 16)), torch.device("cpu"))
    assert imgs.shape == (5, 3, 64, 64) and imgs.min() >= 0 and imgs.max() <= 1


def test_classifier_agreement_counts_requested_class():
    class Fixed(torch.nn.Module):                                           # always predicts class 3
        def forward(self, x):
            out = torch.zeros(x.shape[0], 10); out[:, 3] = 1.0
            return out
    samples = {c: torch.rand(7, 3, 64, 64) for c in (2, 3)}
    mean = torch.zeros(1, 3, 1, 1); std = torch.ones(1, 3, 1, 1)
    r = classifier_agreement(Fixed(), mean, std, samples, torch.device("cpu"))
    assert r["per_class"][3] == 1.0 and r["per_class"][2] == 0.0 and abs(r["overall"] - 0.5) < 1e-9


def test_copy_check_finds_an_exact_copy_at_distance_zero():
    train = torch.rand(50, 3, 64, 64)
    idx, d = nearest_train(train[17:18].clone(), train, torch.device("cpu"))
    assert idx == [17] and d[0] < 1e-6
