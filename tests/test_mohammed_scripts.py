import json
import torch
from src.autoencoder import ConvAutoencoder, add_gaussian_noise, compute_loss
from src.utils import PROJECT_ROOT


def test_step2b_configs_change_exactly_one_thing():
    base = json.loads((PROJECT_ROOT / "configs" / "ae_run1_default.json").read_text())
    expected = {"ae_run2_latent16": {"latent_dim"}, "ae_run3_latent256": {"latent_dim"},
                "ae_run4_denoising": {"denoising", "noise_sigma"}, "ae_vae_bonus": {"is_vae", "beta", "kl_warmup_epochs"}}
    for rid, keys in expected.items():
        c = json.loads((PROJECT_ROOT / "configs" / f"{rid}.json").read_text())
        diff = {k for k in c if c[k] != base[k]} - {"run_id", "member"}
        assert diff == keys, (rid, diff)


def test_denoising_noise_is_input_only_and_clamped():
    x = torch.rand(2, 3, 64, 64); n = add_gaussian_noise(x, 0.1)
    assert n.min() >= 0 and n.max() <= 1 and not torch.equal(n, x)


def test_vae_encode_decode_shapes():
    m = ConvAutoencoder(16, is_vae=True).eval(); x = torch.rand(3, 3, 64, 64)
    mu, lv = m.encode(x)
    assert mu.shape == lv.shape == (3, 16) and m.decode(mu).shape == x.shape
