"""
Milestone 2 — Step 4 (Hazem): Scratch Discriminator / VAE-GAN, Failure Study & Evaluation.

Strictly follows the Milestone 2 requirements:
  - From-scratch discriminator (`DCGANDiscriminator`: four 4x4 stride-2 conv layers
    64->32->16->8->4, channels 64->128->256->512, flatten 8192->1, ~2.76M params;
    `PatchDiscriminator` also retained for optional ablation).
  - ZERO pretrained networks in any training loss (no VGG perceptual loss, no LPIPS).
  - Clean alternating training:
      * Turn 1 (Discriminator): update D on real TRAIN x, reconstructed x_hat, and prior G(z_p).
      * Turn 2 (Encoder + Decoder): freeze D weights (requires_grad=False) so gradients pass
        back through D to the decoder without updating D; state every loss term and weight.
  - Per-epoch P(real) balance curves, loss curves, and automatic failure diagnostics
    (discriminator dominance / mode collapse / NaN divergence).
  - Unconditional & class-conditional Gaussian fitting on TRAIN codes ONLY (never VAL/TEST),
    with a separate 10%-label-only class Gaussian fit for Step 5 synthetic export.
  - Evaluation & comparison (plain VAE vs VAE-GAN):
      * Table 2.3: FID (5,000 generated images vs TRAIN, torchvision InceptionV3 + scipy sqrtm),
        Classifier Agreement, VAL per-pixel MSE in [0, 1], training time, params, peak VRAM.
      * Table 2.4 (representation probe): Linear Probe on frozen posterior mean mu(x)
        of VAE vs VAE-GAN encoder.
      * Figures 3–7: N(0,I) vs Gaussian samples, class-conditional grids, side-by-side VAL
        reconstructions, nearest-TRAIN copy check, and stable vs failed loss & P(real) curves.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import linalg
from sklearn.covariance import LedoitWolf
from sklearn.metrics import accuracy_score, f1_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models, transforms

from src.autoencoder import ConvAutoencoder, ConvDecoder, ConvEncoder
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
# 1. From-Scratch Discriminators (NO pretrained weights anywhere)
# ---------------------------------------------------------------------------

class DCGANDiscriminator(nn.Module):
    """
    From-scratch 64x64x3 DCGAN Discriminator:
      64x64x3 -> 32x32x64 -> 16x16x128 -> 8x8x256 -> 4x4x512 -> Flatten(8192) -> Linear(8192, 1)
    ~2.76M parameters (all trained from scratch). Returns (logits (B, 1), intermediate_features).
    """

    def __init__(
        self,
        base_channels: int = 64,
        use_spectral_norm: bool = True,
        use_batchnorm: bool = False,
    ):
        super().__init__()

        def sn(layer: nn.Module) -> nn.Module:
            return spectral_norm(layer) if use_spectral_norm else layer

        def conv_block(in_c: int, out_c: int, with_bn: bool) -> nn.Sequential:
            layers: list[nn.Module] = [
                sn(nn.Conv2d(in_c, out_c, kernel_size=4, stride=2, padding=1, bias=not with_bn))
            ]
            if with_bn:
                layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return nn.Sequential(*layers)

        self.block1 = conv_block(3, base_channels, False)                     # 64 -> 32
        self.block2 = conv_block(base_channels, base_channels * 2, use_batchnorm)      # 32 -> 16
        self.block3 = conv_block(base_channels * 2, base_channels * 4, use_batchnorm)  # 16 -> 8
        self.block4 = conv_block(base_channels * 4, base_channels * 8, use_batchnorm)  # 8 -> 4
        self.flat_dim = 4 * 4 * (base_channels * 8)  # 8192 when base_channels=64
        self.head = sn(nn.Linear(self.flat_dim, 1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        f1 = self.block1(x)
        f2 = self.block2(f1)
        f3 = self.block3(f2)
        f4 = self.block4(f3)
        logits = self.head(f4.flatten(1))  # (B, 1)
        return logits, [f2, f3, f4]


class PatchDiscriminator(nn.Module):
    """
    From-scratch 64x64x3 convolutional PatchGAN Discriminator with optional Spectral Normalization.
    Returns (patch_logits, intermediate_features) for adversarial and feature-matching losses.
    """

    def __init__(self, base_channels: int = 64, use_spectral_norm: bool = True):
        super().__init__()

        def sn(layer: nn.Module) -> nn.Module:
            return spectral_norm(layer) if use_spectral_norm else layer

        self.block1 = nn.Sequential(
            sn(nn.Conv2d(3, base_channels, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        )  # 64 -> 32
        self.block2 = nn.Sequential(
            sn(nn.Conv2d(base_channels, base_channels * 2, kernel_size=4, stride=2, padding=1, bias=False)),
            nn.BatchNorm2d(base_channels * 2),
            nn.LeakyReLU(0.2, inplace=True),
        )  # 32 -> 16
        self.block3 = nn.Sequential(
            sn(nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=4, stride=2, padding=1, bias=False)),
            nn.BatchNorm2d(base_channels * 4),
            nn.LeakyReLU(0.2, inplace=True),
        )  # 16 -> 8
        self.block4 = nn.Sequential(
            sn(nn.Conv2d(base_channels * 4, base_channels * 8, kernel_size=4, stride=2, padding=1, bias=False)),
            nn.BatchNorm2d(base_channels * 8),
            nn.LeakyReLU(0.2, inplace=True),
        )  # 8 -> 4
        self.head = sn(nn.Conv2d(base_channels * 8, 1, kernel_size=4, stride=1, padding=0))  # 4 -> 1

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        f1 = self.block1(x)
        f2 = self.block2(f1)
        f3 = self.block3(f2)
        f4 = self.block4(f3)
        logits = self.head(f4).view(x.size(0), -1)
        return logits, [f2, f3, f4]


def build_discriminator(config: dict[str, Any]) -> nn.Module:
    disc_type = str(config.get("disc_type", "dcgan")).lower()
    base_ch = int(config.get("disc_base_channels", 64))
    use_sn = bool(config.get("use_spectral_norm", True))
    use_bn = bool(config.get("disc_batchnorm", False))
    if disc_type == "patch":
        return PatchDiscriminator(base_channels=base_ch, use_spectral_norm=use_sn)
    if disc_type == "dcgan":
        return DCGANDiscriminator(base_channels=base_ch, use_spectral_norm=use_sn, use_batchnorm=use_bn)
    raise ValueError(f"Unknown disc_type={disc_type!r}; expected 'dcgan' or 'patch'.")


# ---------------------------------------------------------------------------
# 2. Loss Functions & Alternating Training Loop
# ---------------------------------------------------------------------------

def kl_divergence_per_pixel(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Mean KL divergence normalized by image pixel count (3 * 64 * 64 = 12288)."""
    kl_per_sample = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1)
    return kl_per_sample.mean() / 12288.0


def feature_matching_loss(real_feats: list[torch.Tensor], fake_feats: list[torch.Tensor]) -> torch.Tensor:
    """Mean L2 feature-matching loss across intermediate discriminator layers (from scratch)."""
    loss = torch.tensor(0.0, device=real_feats[0].device)
    for fr, ff in zip(real_feats, fake_feats):
        loss = loss + F.mse_loss(ff, fr.detach())
    return loss / len(real_feats)


def train_vaegan(
    train_loader: DataLoader,
    val_loader: DataLoader,
    run_id: str,
    config: dict[str, Any],
    ckpt_dir: Path | None = None,
    runs_dir: Path | None = None,
    fig_dir: Path | None = None,
    register_ckpt: bool = True,
    csv_path: Path | None = None,
) -> dict[str, Any]:
    """
    Train ConvEncoder + ConvDecoder + Discriminator jointly from scratch using clean
    two-turn alternation:
      Turn 1: Update Discriminator D on real TRAIN x, reconstructed x_hat, prior G(z_p).
      Turn 2: Freeze D (requires_grad=False) and update Encoder E and Decoder/Generator G.
    """
    device = get_device()
    set_seed(int(config.get("seed", 42)))

    latent_dim = int(config.get("latent_dim", 64))
    is_vae = bool(config.get("is_vae", True))
    channels = tuple(config.get("channels", (32, 64, 128)))
    epochs = int(config.get("epochs", 30))
    lr_g = float(config.get("lr_g", 2e-4))
    lr_d = float(config.get("lr_d", 1e-4))
    betas = tuple(config.get("adam_betas", [0.5, 0.999]))
    beta = float(config.get("beta", 1.0)) if is_vae else 0.0
    kl_warmup_epochs = int(config.get("kl_warmup_epochs", 5))
    lambda_pixel = float(config.get("lambda_pixel", 10.0))
    lambda_feat = float(config.get("lambda_feat", 1.0))
    lambda_adv = float(config.get("lambda_adv", 0.05))
    pixel_loss_type = str(config.get("pixel_loss", "l1")).lower()
    real_label_val = float(config.get("real_label_smooth", 0.9))
    d_steps_per_g = max(1, int(config.get("d_steps_per_g", 1)))

    # Optionally warm-start from existing AE/VAE weights (if explicitly requested)
    init_vae_ckpt = config.get("init_vae_ckpt")
    encoder = ConvEncoder(latent_dim=latent_dim, channels=channels, is_vae=is_vae).to(device)
    decoder = ConvDecoder(latent_dim=latent_dim, channels=channels).to(device)
    if init_vae_ckpt and Path(init_vae_ckpt).exists():
        v_ckpt = torch.load(str(init_vae_ckpt), map_location=device, weights_only=False)
        sd = v_ckpt["model_state_dict"]
        encoder.load_state_dict({k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")})
        decoder.load_state_dict({k[len("decoder."):]: v for k, v in sd.items() if k.startswith("decoder.")})

    disc = build_discriminator(config).to(device)

    # Optimize encoder + decoder cleanly with separate optimizers
    opt_e = torch.optim.Adam(encoder.parameters(), lr=lr_g, betas=betas)
    opt_g = torch.optim.Adam(decoder.parameters(), lr=lr_g, betas=betas)
    opt_d = torch.optim.Adam(disc.parameters(), lr=lr_d, betas=betas)
    bce = nn.BCEWithLogitsLoss()

    def pixel_loss_fn(x_hat: torch.Tensor, x_ref: torch.Tensor) -> torch.Tensor:
        if pixel_loss_type == "mse":
            return F.mse_loss(x_hat, x_ref)
        return F.l1_loss(x_hat, x_ref)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_val_mse = float("inf")
    best_epoch = 0
    history: list[dict[str, float]] = []
    failure_events: list[dict[str, Any]] = []
    run_status = "completed"

    target_ckpt_dir = ckpt_dir if ckpt_dir is not None else (PROJECT_ROOT / "checkpoints")
    target_ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = target_ckpt_dir / f"{run_id}_best.pt"
    last_ckpt_path = target_ckpt_dir / f"{run_id}_last.pt"

    # Fixed probe noise to check sample diversity (mode collapse warning)
    fixed_z = torch.randn(32, latent_dim, device=device)

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        encoder.train()
        decoder.train()
        disc.train()

        kl_scale = beta * min(1.0, epoch / max(1, kl_warmup_epochs))
        sums = {
            "d_loss": 0.0,
            "g_loss": 0.0,
            "e_loss": 0.0,
            "l_pixel": 0.0,
            "l_feat": 0.0,
            "l_adv": 0.0,
            "l_kl": 0.0,
            "recon_mse": 0.0,
            "d_real_prob": 0.0,
            "d_rec_prob": 0.0,
            "d_prior_prob": 0.0,
            "d_real_acc": 0.0,
        }
        n_batches = 0
        diverged = False

        for x, _ in train_loader:
            x = x.to(device, non_blocking=True)
            bs = x.size(0)

            # Encode & decode (reparameterised when is_vae=True, deterministic when is_vae=False)
            mu, logvar = encoder.encode(x)
            if is_vae and logvar is not None:
                std = torch.exp(0.5 * logvar)
                z = mu + std * torch.randn_like(std)
            else:
                z = mu
            x_hat = decoder(z)
            z_prior = torch.randn(bs, latent_dim, device=device)
            x_prior = decoder(z_prior)

            # ---- TURN 1: Update Discriminator (D learns real vs generated) ----
            for p in disc.parameters():
                p.requires_grad_(True)
            d_loss_val = 0.0
            for _ in range(d_steps_per_g):
                opt_d.zero_grad(set_to_none=True)
                d_real_logits, _ = disc(x)
                d_rec_logits, _ = disc(x_hat.detach())
                d_prior_logits, _ = disc(x_prior.detach())

                real_targets = torch.full_like(d_real_logits, real_label_val)
                fake_targets = torch.zeros_like(d_rec_logits)

                d_loss = (
                    bce(d_real_logits, real_targets)
                    + 0.5 * bce(d_rec_logits, fake_targets)
                    + 0.5 * bce(d_prior_logits, fake_targets)
                )
                d_loss.backward()
                opt_d.step()
                d_loss_val = float(d_loss.item())

            # ---- TURN 2: Freeze D; pass adversarial gradient back to G (and feature loss to E) ----
            for p in disc.parameters():
                p.requires_grad_(False)
            opt_e.zero_grad(set_to_none=True)
            opt_g.zero_grad(set_to_none=True)

            with torch.no_grad():
                _, real_feats = disc(x)
            d_rec_logits_g, rec_feats = disc(x_hat)
            d_prior_logits_g, _ = disc(x_prior)

            l_pixel = pixel_loss_fn(x_hat, x)
            l_feat = feature_matching_loss(real_feats, rec_feats) if lambda_feat > 0.0 else torch.tensor(0.0, device=device)
            l_kl = kl_divergence_per_pixel(mu, logvar) if (is_vae and logvar is not None) else torch.tensor(0.0, device=device)
            l_adv = 0.5 * (
                bce(d_rec_logits_g, torch.ones_like(d_rec_logits_g))
                + bce(d_prior_logits_g, torch.ones_like(d_prior_logits_g))
            )

            # Joint backward (D is frozen via requires_grad=False so adversarial gradients
            # flow cleanly back through D into Encoder + Decoder without updating D):
            #   total_loss = lambda_pixel*L_pixel + lambda_feat*L_feat + kl_scale*L_KL + lambda_adv*L_adv
            base_loss = lambda_pixel * l_pixel + lambda_feat * l_feat + kl_scale * l_kl
            total_loss = base_loss + lambda_adv * l_adv
            total_loss.backward()
            opt_e.step()
            opt_g.step()

            # Check for NaN divergence
            if not (math.isfinite(d_loss_val) and math.isfinite(float(total_loss.item()))):
                diverged = True
                failure_events.append({"epoch": epoch, "type": "nan_divergence"})
                run_status = "failed_nan_divergence"
                break

            with torch.no_grad():
                recon_mse = F.mse_loss(x_hat, x).item()
                d_real_prob = torch.sigmoid(d_real_logits).mean().item()
                d_rec_prob = torch.sigmoid(d_rec_logits).mean().item()
                d_prior_prob = torch.sigmoid(d_prior_logits).mean().item()
                d_real_acc = (torch.sigmoid(d_real_logits) > 0.5).float().mean().item()

            sums["d_loss"] += d_loss_val
            sums["g_loss"] += float((lambda_pixel * l_pixel + lambda_feat * l_feat + lambda_adv * l_adv).item())
            sums["e_loss"] += float(base_loss.item())
            sums["l_pixel"] += float(l_pixel.item())
            sums["l_feat"] += float(l_feat.item())
            sums["l_adv"] += float(l_adv.item())
            sums["l_kl"] += float(l_kl.item())
            sums["recon_mse"] += recon_mse
            sums["d_real_prob"] += d_real_prob
            sums["d_rec_prob"] += d_rec_prob
            sums["d_prior_prob"] += d_prior_prob
            sums["d_real_acc"] += d_real_acc
            n_batches += 1

        if diverged:
            break

        # Validation reconstruction MSE (deterministic posterior mean mu) & active latent units
        encoder.eval()
        decoder.eval()
        val_mse_sum = 0.0
        val_count = 0
        all_vmu: list[torch.Tensor] = []
        with torch.no_grad():
            for vx, _ in val_loader:
                vx = vx.to(device, non_blocking=True)
                vmu, _ = encoder.encode(vx)
                vx_hat = decoder(vmu)
                val_mse_sum += F.mse_loss(vx_hat, vx, reduction="sum").item()
                val_count += vx.numel()
                all_vmu.append(vmu.cpu())
            prior_probe = decoder(fixed_z)
            # Average pixel std across the 32 generated samples (low -> mode collapse)
            sample_diversity_std = float(prior_probe.std(dim=0).mean().item())

        val_mse = val_mse_sum / max(val_count, 1)
        val_mu_cat = torch.cat(all_vmu, dim=0)
        active_units = int((torch.var(val_mu_cat, dim=0, unbiased=False) > 0.01).sum().item())

        denom = max(n_batches, 1)
        ep_rec = {
            "epoch": epoch,
            "d_loss": round(sums["d_loss"] / denom, 6),
            "g_loss": round(sums["g_loss"] / denom, 6),
            "e_loss": round(sums["e_loss"] / denom, 6),
            "l_pixel": round(sums["l_pixel"] / denom, 6),
            "l_feat": round(sums["l_feat"] / denom, 6),
            "l_adv": round(sums["l_adv"] / denom, 6),
            "l_kl": round(sums["l_kl"] / denom, 6),
            "train_recon_mse": round(sums["recon_mse"] / denom, 6),
            "val_recon_mse": round(val_mse, 6),
            "d_real_prob": round(sums["d_real_prob"] / denom, 4),
            "d_rec_prob": round(sums["d_rec_prob"] / denom, 4),
            "d_prior_prob": round(sums["d_prior_prob"] / denom, 4),
            "d_real_acc": round(sums["d_real_acc"] / denom, 4),
            "sample_diversity_std": round(sample_diversity_std, 4),
            "active_latent_units": active_units,
        }
        history.append(ep_rec)

        # Automatic failure-mode diagnostics
        if ep_rec["d_loss"] < 0.1 or (ep_rec["d_real_prob"] > 0.95 and ep_rec["d_prior_prob"] < 0.05):
            failure_events.append({
                "epoch": epoch,
                "type": "discriminator_dominance",
                "d_loss": ep_rec["d_loss"],
                "d_real_prob": ep_rec["d_real_prob"],
                "d_prior_prob": ep_rec["d_prior_prob"],
            })
        elif ep_rec["d_real_acc"] > 0.98:
            failure_events.append({
                "epoch": epoch,
                "type": "discriminator_saturation",
                "d_real_acc": ep_rec["d_real_acc"],
            })
        if sample_diversity_std < 0.05:
            failure_events.append({
                "epoch": epoch,
                "type": "mode_collapse_warning",
                "sample_diversity_std": ep_rec["sample_diversity_std"],
            })

        state_payload = {
            "encoder_state_dict": encoder.state_dict(),
            "decoder_state_dict": decoder.state_dict(),
            "discriminator_state_dict": disc.state_dict(),
            "config": config,
            "epoch": epoch,
            "best_val_mse": min(best_val_mse, val_mse),
            "val_mse": val_mse,
            "history": history,
        }
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_epoch = epoch
            torch.save(state_payload, best_ckpt_path)

        if epoch == epochs:
            torch.save(state_payload, last_ckpt_path)

        if config.get("verbose", False) and (epoch == 1 or epoch % 5 == 0 or epoch == epochs):
            print(
                f"[{run_id}] Ep {epoch:02d}/{epochs} | D={ep_rec['d_loss']:.3f} G={ep_rec['g_loss']:.3f} "
                f"| P(r|x)={ep_rec['d_real_prob']:.2f} P(r|rec)={ep_rec['d_rec_prob']:.2f} P(r|p)={ep_rec['d_prior_prob']:.2f} "
                f"| VAL MSE={val_mse:.5f} | div={sample_diversity_std:.3f}"
            )

    # Restore D grads flag
    for p in disc.parameters():
        p.requires_grad_(True)

    elapsed = time.perf_counter() - t0
    peak_mem_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == "cuda"
        else 0.0
    )

    # Determine final health flag for failure documentation
    dom_count = sum(1 for e in failure_events if e["type"] in {"discriminator_dominance", "nan_divergence"})
    if run_status == "completed" and dom_count >= max(3, epochs // 3):
        run_status = "unstable_d_dominance"

    if fig_dir is not None or (PROJECT_ROOT / "results" / "figures").exists():
        target_fig = (fig_dir if fig_dir is not None else (PROJECT_ROOT / "results" / "figures")) / f"fig_m2_{run_id}_losses.png"
        plot_vaegan_losses(history, target_fig, title=f"VAE-GAN Dynamics: {run_id}")

    metrics = {
        "best_epoch": best_epoch,
        "best_val_mse": round(best_val_mse, 6) if math.isfinite(best_val_mse) else None,
        "final_val_mse": history[-1]["val_recon_mse"] if history else None,
        "final_d_loss": history[-1]["d_loss"] if history else None,
        "final_g_loss": history[-1]["g_loss"] if history else None,
        "final_d_real_prob": history[-1]["d_real_prob"] if history else None,
        "final_d_rec_prob": history[-1]["d_rec_prob"] if history else None,
        "final_d_prior_prob": history[-1]["d_prior_prob"] if history else None,
        "final_sample_diversity_std": history[-1]["sample_diversity_std"] if history else None,
        "active_latent_units": history[-1]["active_latent_units"] if history else None,
        "failure_event_count": len(failure_events),
        "d_dominance_epochs": dom_count,
        "params_encoder": count_parameters(encoder)["total"],
        "params_decoder": count_parameters(decoder)["total"],
        "params_discriminator": count_parameters(disc)["total"],
        "params_kept_after_training": count_parameters(encoder)["total"] + count_parameters(decoder)["total"],
    }

    save_run_record(
        run_id=run_id,
        member="Hazem",
        config=config,
        metrics=metrics,
        session_time_sec=elapsed,
        peak_gpu_memory_mb=peak_mem_mb,
        status=run_status,
        extra={
            "loss_terms": {
                "pixel_loss": pixel_loss_type,
                "lambda_pixel": lambda_pixel,
                "lambda_feat": lambda_feat,
                "lambda_adv": lambda_adv,
                "beta_kl": beta,
                "kl_warmup_epochs": kl_warmup_epochs,
                "real_label_smooth": real_label_val,
                "uses_pretrained_loss": False,
            },
            "history": history,
            "failure_events": failure_events,
            "checkpoint": str(best_ckpt_path),
        },
        runs_dir=runs_dir,
    )

    model_family = "VAE-GAN" if is_vae else "AE-GAN"
    if register_ckpt and best_ckpt_path.exists():
        register_checkpoint(
            checkpoint_path=best_ckpt_path,
            checkpoint_id=run_id,
            run_id=run_id,
            member="Hazem",
            milestone="M2",
            model_name=f"{model_family}({config.get('disc_type', 'dcgan')}, d={latent_dim})",
            val_metric_name="val_recon_mse",
            val_metric_value=best_val_mse,
            csv_path=csv_path,
        )

    return {
        "run_id": run_id,
        "status": run_status,
        "checkpoint_path": best_ckpt_path,
        "last_checkpoint_path": last_ckpt_path,
        "metrics": metrics,
        "history": history,
        "failure_events": failure_events,
    }


# ---------------------------------------------------------------------------
# 3. Gaussian Fitting & Sampling (TRAIN only; 10%-only for Step 5)
# ---------------------------------------------------------------------------

def fit_gaussian(
    codes: np.ndarray,
    cov_type: str = "shrinkage",
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fit a multivariate Gaussian (mean, cov) to latent codes.
    Uses Ledoit-Wolf shrinkage by default for reliable estimation when N/d is small
    (e.g., ~117 codes per class at 10% labels).
    """
    codes = np.asarray(codes, dtype=np.float64)
    mean = codes.mean(axis=0)
    d = codes.shape[1]
    if cov_type == "diag":
        var = np.var(codes, axis=0, ddof=1) + eps
        cov = np.diag(var)
    elif cov_type == "shrinkage":
        lw = LedoitWolf().fit(codes)
        cov = lw.covariance_ + eps * np.eye(d, dtype=np.float64)
    elif cov_type == "full":
        cov = np.cov(codes, rowvar=False) + eps * np.eye(d, dtype=np.float64)
    else:
        raise ValueError(f"Unknown cov_type={cov_type!r}; expected 'shrinkage', 'diag', or 'full'.")
    return mean, cov


def sample_from_gaussian(
    mean: np.ndarray,
    cov: np.ndarray,
    num_samples: int,
    seed: int = 42,
) -> np.ndarray:
    """Draw z = mu + L @ eps using Cholesky factorization Sigma = L L^T."""
    rng = np.random.default_rng(seed)
    d = mean.shape[0]
    try:
        L = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        cov_reg = cov + 1e-3 * np.eye(d, dtype=np.float64)
        L = np.linalg.cholesky(cov_reg)
    eps = rng.standard_normal((num_samples, d))
    return (mean[None, :] + eps @ L.T).astype(np.float32)


@torch.no_grad()
def extract_mu_features(
    encoder: ConvEncoder,
    loader: DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode images once into frozen posterior mean mu(x) without sampling noise."""
    encoder.eval()
    zs, ys = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        mu, _ = encoder.encode(x)
        zs.append(mu.cpu())
        ys.append(y.cpu())
    return torch.cat(zs, dim=0), torch.cat(ys, dim=0)


@torch.no_grad()
def decode_latent_codes(
    decoder: ConvDecoder,
    codes: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    """Decode numpy latent codes (N, d) into uint8 RGB images (N, 64, 64, 3)."""
    decoder = decoder.to(device).eval()
    out: list[np.ndarray] = []
    for i in range(0, len(codes), batch_size):
        zb = torch.from_numpy(codes[i:i + batch_size]).float().to(device)
        imgs = (decoder(zb).clamp(0.0, 1.0) * 255.0).byte().permute(0, 2, 3, 1).cpu().numpy()
        out.append(imgs)
    return np.concatenate(out, axis=0)


@torch.no_grad()
def generate_prior_samples(
    decoder: ConvDecoder,
    latent_dim: int,
    num_samples: int = 64,
    seed: int = 42,
) -> np.ndarray:
    """Sample z ~ N(0, I) and decode to uint8 (N, 64, 64, 3) images."""
    rng = np.random.default_rng(seed)
    codes = rng.standard_normal((num_samples, latent_dim)).astype(np.float32)
    return decode_latent_codes(decoder, codes, device=get_device())


def fit_class_gaussians(
    z_train: np.ndarray,
    y_train: np.ndarray,
    num_classes: int = 10,
    cov_type: str = "shrinkage",
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Fit one Gaussian per class on the provided TRAIN codes ONLY."""
    params: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for c in range(num_classes):
        zc = z_train[y_train == c]
        if len(zc) < 2:
            raise ValueError(f"Class {c} has fewer than 2 samples ({len(zc)}) to fit a Gaussian.")
        params[c] = fit_gaussian(zc, cov_type=cov_type)
    return params


def generate_class_conditional_samples(
    decoder: ConvDecoder,
    class_gaussians: dict[int, tuple[np.ndarray, np.ndarray]],
    samples_per_class: int,
    device: torch.device,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate equal numbers of class-conditional samples for every class."""
    all_imgs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    for c in sorted(class_gaussians.keys()):
        mean, cov = class_gaussians[c]
        zc = sample_from_gaussian(mean, cov, samples_per_class, seed=seed + c * 1009)
        imgs_c = decode_latent_codes(decoder, zc, device=device)
        all_imgs.append(imgs_c)
        all_labels.append(np.full(samples_per_class, c, dtype=np.int64))
    return np.concatenate(all_imgs, axis=0), np.concatenate(all_labels, axis=0)


# ---------------------------------------------------------------------------
# 4. Evaluation Metrics: FID-5000, Classifier Agreement, Copy Check, Probe
# ---------------------------------------------------------------------------

def _get_inception_feature_extractor(device: torch.device) -> nn.Module:
    weights = models.Inception_V3_Weights.DEFAULT
    net = models.inception_v3(weights=weights, transform_input=False)
    net.fc = nn.Identity()  # Output 2048-D pool3 features
    net.eval().to(device)
    return net


@torch.no_grad()
def _extract_inception_features(
    images_uint8: np.ndarray,
    net: nn.Module,
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    """Compute 2048-D InceptionV3 pool3 features for uint8 (N, 64, 64, 3) images."""
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    feats: list[np.ndarray] = []
    for i in range(0, len(images_uint8), batch_size):
        batch = torch.from_numpy(images_uint8[i:i + batch_size]).permute(0, 3, 1, 2).float().to(device) / 255.0
        batch = F.interpolate(batch, size=(299, 299), mode="bilinear", align_corners=False)
        batch = (batch - mean) / std
        f = net(batch)
        if isinstance(f, tuple):
            f = f[0]
        feats.append(f.cpu().numpy())
    return np.concatenate(feats, axis=0)


def compute_fid_from_features(real_feats: np.ndarray, fake_feats: np.ndarray) -> float:
    """Standard Fréchet Distance between two Gaussian feature distributions."""
    mu1, mu2 = real_feats.mean(axis=0), fake_feats.mean(axis=0)
    sigma1 = np.cov(real_feats, rowvar=False)
    sigma2 = np.cov(fake_feats, rowvar=False)
    diff = mu1 - mu2
    covmean = linalg.sqrtm(sigma1 @ sigma2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = float(diff @ diff + np.trace(sigma1 + sigma2 - 2.0 * covmean))
    return max(0.0, fid)


@torch.no_grad()
def compute_fid_torchmetrics(
    real_imgs_uint8: np.ndarray,
    fake_imgs_uint8: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> float:
    """
    Compute FID using torchmetrics FrechetInceptionDistance(feature=2048, normalize=False)
    on uint8 (N, 64, 64, 3) images. Matches Mohammed's Step 3 FID library.
    """
    from torchmetrics.image.fid import FrechetInceptionDistance

    fid_metric = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
    for i in range(0, len(real_imgs_uint8), batch_size):
        batch = torch.from_numpy(real_imgs_uint8[i:i + batch_size]).permute(0, 3, 1, 2).to(device)
        fid_metric.update(batch, real=True)
    for i in range(0, len(fake_imgs_uint8), batch_size):
        batch = torch.from_numpy(fake_imgs_uint8[i:i + batch_size]).permute(0, 3, 1, 2).to(device)
        fid_metric.update(batch, real=False)
    return float(fid_metric.compute().item())


def find_nearest_train_images(
    gen_imgs_uint8: np.ndarray,
    train_imgs_uint8: np.ndarray,
    num_query: int = 8,
) -> list[dict[str, Any]]:
    """
    Copy check: for selected generated images, find the nearest TRAIN image
    by normalized pixel RMSE in [0, 1].
    """
    tr = train_imgs_uint8.astype(np.float32) / 255.0
    tr_flat = tr.reshape(len(tr), -1)
    tr_norm_sq = np.sum(tr_flat * tr_flat, axis=1)

    results: list[dict[str, Any]] = []
    n_pix = float(tr_flat.shape[1])
    for i in range(min(num_query, len(gen_imgs_uint8))):
        g = gen_imgs_uint8[i].astype(np.float32) / 255.0
        g_flat = g.reshape(-1)
        g_norm_sq = float(np.sum(g_flat * g_flat))
        dists_sq = np.maximum(0.0, tr_norm_sq + g_norm_sq - 2.0 * (tr_flat @ g_flat))
        nn_idx = int(np.argmin(dists_sq))
        rmse = float(np.sqrt(dists_sq[nn_idx] / n_pix))
        results.append({
            "gen_idx": i,
            "train_idx": nn_idx,
            "pixel_rmse": round(rmse, 4),
            "gen_img": gen_imgs_uint8[i],
            "train_img": train_imgs_uint8[nn_idx],
        })
    return results


@torch.no_grad()
def evaluate_classifier_agreement(
    syn_imgs_uint8: np.ndarray,
    syn_labels: np.ndarray,
    clf_ckpt_path: Path,
    stats_path: Path,
    device: torch.device,
    batch_size: int = 128,
) -> float | None:
    """
    Measure fraction of class-conditional generated images predicted as their
    requested class by a saved classifier checkpoint.
    """
    if not clf_ckpt_path.exists():
        return None
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    mean = torch.tensor(stats["train_rgb_mean"], device=device).view(1, 3, 1, 1)
    std = torch.tensor(stats["train_rgb_std"], device=device).view(1, 3, 1, 1)

    ckpt = torch.load(str(clf_ckpt_path), map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model_name = str(cfg.get("model_name", ""))

    # Support M1 ResNet-18 ceiling and M1 EncoderClassifier
    if "resnet18" in model_name.lower() or "c4_resnet18" in clf_ckpt_path.name.lower():
        net = models.resnet18(weights=None)
        net.fc = nn.Linear(net.fc.in_features, 10)
        sd = ckpt["model_state_dict"]
        cleaned: dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            nk = k[len("backbone."):] if k.startswith("backbone.") else k
            if nk.startswith("fc.1."):
                nk = "fc." + nk[len("fc.1."):]
            cleaned[nk] = v
        net.load_state_dict(cleaned)
        net.to(device).eval()
        is_224 = True
        im_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        im_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    else:
        from src.classifiers_end2end import EncoderClassifier
        base_enc = ConvEncoder(latent_dim=int(cfg.get("latent_dim", 256)), channels=(32, 64, 128), is_vae=False)
        net = EncoderClassifier(
            base_encoder=base_enc,
            latent_dim=int(cfg.get("latent_dim", 256)),
            head_type=str(cfg.get("head_type", "mlp")),
            from_scratch=False,
        )
        net.load_state_dict(ckpt["model_state_dict"])
        net.to(device).eval()
        is_224 = False

    correct = 0
    total = len(syn_labels)
    for i in range(0, total, batch_size):
        x = torch.from_numpy(syn_imgs_uint8[i:i + batch_size]).permute(0, 3, 1, 2).float().to(device) / 255.0
        y = torch.from_numpy(syn_labels[i:i + batch_size]).to(device)
        if is_224:
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            x = (x - im_mean) / im_std
        else:
            x = (x - mean) / std
        preds = net(x).argmax(dim=1)
        correct += int((preds == y).sum().item())
    return float(correct / max(total, 1))


def evaluate_frozen_linear_probe(
    encoder: ConvEncoder,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader | None = None,
    num_classes: int = 10,
    epochs: int = 100,
    lr: float = 1e-2,
    seed: int = 42,
) -> dict[str, float]:
    """Train a linear probe on cached frozen posterior mean mu(x) (no sampling noise)."""
    device = get_device()
    set_seed(seed)
    encoder = encoder.to(device)
    z_train, y_train = extract_mu_features(encoder, train_loader, device)
    z_val, y_val = extract_mu_features(encoder, val_loader, device)

    probe = nn.Linear(z_train.size(1), num_classes).to(device)
    opt = torch.optim.Adam(probe.parameters(), lr=lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    probe_loader = DataLoader(TensorDataset(z_train, y_train), batch_size=256, shuffle=True)

    for _ in range(epochs):
        probe.train()
        for zb, yb in probe_loader:
            zb, yb = zb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(probe(zb), yb)
            loss.backward()
            opt.step()

    probe.eval()
    with torch.no_grad():
        val_pred = probe(z_val.to(device)).argmax(dim=1).cpu().numpy()
    res = {
        "val_top1_acc": float(accuracy_score(y_val.numpy(), val_pred)),
        "val_macro_f1": float(f1_score(y_val.numpy(), val_pred, average="macro", zero_division=0)),
    }
    if test_loader is not None:
        z_test, y_test = extract_mu_features(encoder, test_loader, device)
        with torch.no_grad():
            test_pred = probe(z_test.to(device)).argmax(dim=1).cpu().numpy()
        res["test_top1_acc"] = float(accuracy_score(y_test.numpy(), test_pred))
        res["test_macro_f1"] = float(f1_score(y_test.numpy(), test_pred, average="macro", zero_division=0))
    return res


@torch.no_grad()
def evaluate_val_mse(
    encoder: ConvEncoder,
    decoder: ConvDecoder,
    val_loader: DataLoader,
    device: torch.device,
) -> float:
    encoder.to(device).eval()
    decoder.to(device).eval()
    mse_sum = 0.0
    n_elems = 0
    for vx, _ in val_loader:
        vx = vx.to(device, non_blocking=True)
        mu, _ = encoder.encode(vx)
        recon = decoder(mu)
        mse_sum += float(F.mse_loss(recon, vx, reduction="sum").item())
        n_elems += vx.numel()
    return mse_sum / max(n_elems, 1)


# ---------------------------------------------------------------------------
# 5. Plotting Helpers (Required Figures 3–7)
# ---------------------------------------------------------------------------

def plot_vaegan_losses(history: list[dict[str, float]], out_path: Path, title: str = "VAE-GAN Training Dynamics") -> None:
    if not history:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [h["epoch"] for h in history]
    has_probs = "d_real_prob" in history[0]
    fig, axes = plt.subplots(1, 2 if has_probs else 1, figsize=(12 if has_probs else 8, 4.5))
    ax0 = axes[0] if has_probs else axes
    ax0.plot(epochs, [h["d_loss"] for h in history], label="Discriminator Loss", linewidth=1.8)
    ax0.plot(epochs, [h["g_loss"] for h in history], label="Generator Loss", linewidth=1.8)
    ax0.plot(epochs, [h["val_recon_mse"] * 100.0 for h in history], label="VAL MSE ×100", linestyle="--", linewidth=1.5)
    ax0.set_xlabel("Epoch")
    ax0.set_ylabel("Loss")
    ax0.set_title(title)
    ax0.grid(True, alpha=0.3)
    ax0.legend()

    if has_probs:
        ax1 = axes[1]
        ax1.plot(epochs, [h["d_real_prob"] for h in history], label="P(real | TRAIN x)", linewidth=1.8, color="#16a34a")
        ax1.plot(epochs, [h["d_rec_prob"] for h in history], label="P(real | recon x̂)", linewidth=1.8, color="#2563eb")
        ax1.plot(epochs, [h["d_prior_prob"] for h in history], label="P(real | prior G(z))", linewidth=1.8, color="#dc2626")
        ax1.axhline(0.5, color="black", linestyle=":", linewidth=1.2, label="Balance = 0.5")
        ax1.set_ylim(-0.02, 1.02)
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Discriminator P(real)")
        ax1.set_title("Discriminator Balance Curve")
        ax1.grid(True, alpha=0.3)
        ax1.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_fig7_stable_vs_failed(
    stable_hist: list[dict[str, float]],
    stable_label: str,
    failed_runs: list[tuple[str, list[dict[str, float]]]],
    out_path: Path,
) -> None:
    """Figure 7: Loss & P(real) curves comparing stable VAE-GAN against failed run(s)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_cols = 1 + len(failed_runs)
    fig, axes = plt.subplots(2, n_cols, figsize=(5.8 * n_cols, 7.6), squeeze=False)
    all_runs = [(stable_label, stable_hist)] + failed_runs

    for col, (label, hist) in enumerate(all_runs):
        ep = [h["epoch"] for h in hist]
        ax_l = axes[0, col]
        ax_l.plot(ep, [h["d_loss"] for h in hist], label="D loss", linewidth=1.8, color="#1e3a8a")
        ax_l.plot(ep, [h["g_loss"] for h in hist], label="G loss", linewidth=1.8, color="#ea580c")
        if "l_adv" in hist[0]:
            ax_l.plot(ep, [h["l_adv"] for h in hist], label="Adv loss", linestyle="--", linewidth=1.4, color="#9333ea")
        ax_l.set_title(label, fontweight="bold")
        ax_l.set_xlabel("Epoch")
        ax_l.set_ylabel("Loss")
        ax_l.grid(True, alpha=0.3)
        ax_l.legend(fontsize=8)

        ax_p = axes[1, col]
        if "d_real_prob" in hist[0]:
            ax_p.plot(ep, [h["d_real_prob"] for h in hist], label="P(real | x)", linewidth=1.8, color="#16a34a")
            ax_p.plot(ep, [h["d_rec_prob"] for h in hist], label="P(real | x̂)", linewidth=1.8, color="#2563eb")
            ax_p.plot(ep, [h["d_prior_prob"] for h in hist], label="P(real | prior)", linewidth=1.8, color="#dc2626")
            ax_p.axhline(0.5, color="black", linestyle=":", linewidth=1.2)
            ax_p.set_ylim(-0.02, 1.02)
            ax_p.set_ylabel("Discriminator P(real)")
            ax_p.set_xlabel("Epoch")
            ax_p.grid(True, alpha=0.3)
            ax_p.legend(fontsize=8)

    plt.suptitle("Milestone 2 Figure 7 — VAE-GAN Loss & Discriminator Balance: Stable vs. Failed Runs", fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_image_grid_pair(
    imgs_left: np.ndarray,
    imgs_right: np.ndarray,
    title_left: str,
    title_right: str,
    out_path: Path,
    grid_n: int = 8,
) -> None:
    """Plot two 8x8 (64-image) sample grids side by side (Figure 3)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 6.5))
    for ax, imgs, title in ((axes[0], imgs_left, title_left), (axes[1], imgs_right, title_right)):
        canvas = np.zeros((grid_n * 64, grid_n * 64, 3), dtype=np.uint8)
        for idx in range(min(grid_n * grid_n, len(imgs))):
            r, c = divmod(idx, grid_n)
            canvas[r * 64:(r + 1) * 64, c * 64:(c + 1) * 64] = imgs[idx]
        ax.imshow(canvas)
        ax.set_title(title, fontweight="bold")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_class_samples_comparison(
    vae_imgs: np.ndarray,
    vaegan_imgs: np.ndarray,
    class_names: list[str],
    samples_per_class: int,
    out_path: Path,
    base_label: str = "Plain VAE",
    gan_label: str = "VAE-GAN (Scratch D)",
) -> None:
    """Figure 4: Side-by-side class-conditional samples (every class) from the base model vs the discriminator model."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_cls = len(class_names)
    k = min(4, samples_per_class)
    fig, axes = plt.subplots(n_cls, 2 * k, figsize=(2 * k * 1.25 + 1.2, n_cls * 1.25))
    for c in range(n_cls):
        base = c * samples_per_class
        for j in range(k):
            ax_l = axes[c, j]
            ax_l.imshow(vae_imgs[base + j])
            ax_l.set_xticks([])
            ax_l.set_yticks([])
            if c == 0 and j == k // 2:
                ax_l.set_title(base_label, fontweight="bold")
            if j == 0:
                ax_l.set_ylabel(f"{c}: {class_names[c][:12]}", fontsize=7.5, rotation=0, labelpad=48, va="center")

            ax_r = axes[c, k + j]
            ax_r.imshow(vaegan_imgs[base + j])
            ax_r.set_xticks([])
            ax_r.set_yticks([])
            if c == 0 and j == k // 2:
                ax_r.set_title(gan_label, fontweight="bold")

    plt.suptitle(f"Milestone 2 Figure 4 — Class-Conditional Samples: {base_label} vs. {gan_label}", fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def plot_val_rebuilds_comparison(
    vae_model: ConvAutoencoder,
    vaegan_enc: ConvEncoder,
    vaegan_dec: ConvDecoder,
    val_ds: NPZImageDataset,
    class_names: list[str],
    device: torch.device,
    out_path: Path,
    base_label: str = "Plain VAE",
    gan_label: str = "VAE-GAN",
) -> None:
    """Figure 5: Same VAL images rebuilt by the base model vs. the discriminator model side by side."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vae_model.to(device).eval()
    vaegan_enc.to(device).eval()
    vaegan_dec.to(device).eval()

    n_cls = len(class_names)
    fig, axes = plt.subplots(3, n_cls, figsize=(n_cls * 1.45, 4.7))
    labels = val_ds.labels
    for c in range(n_cls):
        idx = int(np.where(labels == c)[0][0])
        x, _ = val_ds[idx]
        x_b = x.unsqueeze(0).to(device)
        v_mu, _ = vae_model.encode(x_b)
        v_rec = vae_model.decode(v_mu)[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        vg_mu, _ = vaegan_enc.encode(x_b)
        vg_rec = vaegan_dec(vg_mu)[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        orig = x.permute(1, 2, 0).numpy()

        for row, img in enumerate((orig, v_rec, vg_rec)):
            ax = axes[row, c]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(class_names[c][:11], fontsize=8)
    axes[0, 0].set_ylabel("Original VAL", fontsize=9, fontweight="bold")
    axes[1, 0].set_ylabel(base_label, fontsize=9, fontweight="bold")
    axes[2, 0].set_ylabel(gan_label, fontsize=9, fontweight="bold")
    plt.suptitle(f"Milestone 2 Figure 5 — Same VAL Image Reconstructions: Original vs. {base_label} vs. {gan_label}", fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_copy_check(nn_results: list[dict[str, Any]], out_path: Path, title: str = "Copy Check: Generated vs Nearest TRAIN") -> None:
    """Figure 6: Generated samples side-by-side with their nearest TRAIN image."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(nn_results)
    fig, axes = plt.subplots(2, n, figsize=(n * 1.6, 3.6))
    for i, item in enumerate(nn_results):
        axes[0, i].imshow(item["gen_img"])
        axes[0, i].set_xticks([])
        axes[0, i].set_yticks([])
        axes[0, i].set_title(f"RMSE={item['pixel_rmse']:.3f}", fontsize=8)

        axes[1, i].imshow(item["train_img"])
        axes[1, i].set_xticks([])
        axes[1, i].set_yticks([])
    axes[0, 0].set_ylabel("Generated", fontsize=9, fontweight="bold")
    axes[1, 0].set_ylabel("Nearest TRAIN", fontsize=9, fontweight="bold")
    plt.suptitle(title, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Full Milestone 2 Step 4 Orchestrator
# ---------------------------------------------------------------------------

def run_full_m2_step4(args: argparse.Namespace) -> None:
    device = get_device()
    data = np.load(str(args.npz))
    class_names = [str(c) for c in data["class_names"]]
    train_imgs_uint8 = data["X_train"]
    train_labels = data["y_train"].astype(np.int64)

    split_10_path = PROJECT_ROOT / "data" / "splits" / "train_10pct_idx.json"
    raw_10 = json.loads(split_10_path.read_text(encoding="utf-8"))
    idx_10 = np.asarray(raw_10["indices_into_X_train"] if isinstance(raw_10, dict) else raw_10, dtype=np.int64)

    train_ds = NPZImageDataset(args.npz, split="train")
    val_ds = NPZImageDataset(args.npz, split="val")
    test_ds = NPZImageDataset(args.npz, split="test")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    train_eval_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    is_vae = bool(getattr(args, "is_vae", True))
    model_family = "VAE-GAN" if is_vae else "AE-GAN"
    base_label = f"Plain VAE (M1 ae_vae_bonus, d={args.latent_dim})" if is_vae else f"Chosen AE (M1 ae_run3_latent256, d={args.latent_dim})"
    fig_tag = "vaegan" if is_vae else "aegan_run3"
    base_tag = "vae" if is_vae else "ae_run3"
    base_run_stem = args.vae_ckpt.stem.replace("_best", "")
    table_suffix = "" if is_vae else "_run3"

    # 1. Failed / Unstabilised Run (documents early discriminator dominance + loss curve)
    fail_res = None
    if args.eval_only:
        stable_ckpt_path = PROJECT_ROOT / "checkpoints" / f"{args.run_id}_best.pt"
        if not stable_ckpt_path.exists():
            raise FileNotFoundError(f"--eval-only requires saved checkpoint at {stable_ckpt_path}.")
        stable_run_json = PROJECT_ROOT / "results" / "runs" / f"{args.run_id}.json"
        stable_run_rec = json.loads(stable_run_json.read_text(encoding="utf-8"))
        stable_res = {
            "checkpoint_path": stable_ckpt_path,
            "metrics": stable_run_rec["metrics"],
            "history": stable_run_rec.get("history", []),
        }
        print(f"=== Eval-Only Mode ({model_family}, d={args.latent_dim}): Loaded {stable_ckpt_path} ===")
    else:
        if args.run_failure_study:
            fail_id = "m2_vaegan_fail_nodamp" if is_vae else f"{args.run_id}_fail_nodamp"
            fail_cfg = {
                "model_type": f"{fig_tag}_scratch_unstabilised",
                "is_vae": is_vae,
                "disc_type": "dcgan",
                "disc_base_channels": 64,
                "disc_batchnorm": False,
                "use_spectral_norm": False,
                "real_label_smooth": 1.0,
                "latent_dim": args.latent_dim,
                "channels": [32, 64, 128],
                "epochs": args.fail_epochs,
                "batch_size": args.batch_size,
                "lr_g": 2e-4,
                "lr_d": 1e-3,
                "adam_betas": [0.5, 0.999],
                "pixel_loss": "l1",
                "lambda_pixel": 1.0,
                "lambda_feat": 0.0,
                "lambda_adv": 1.0,
                "beta": 1.0 if is_vae else 0.0,
                "kl_warmup_epochs": 5 if is_vae else 0,
                "d_steps_per_g": 2,
                "seed": args.seed,
                "verbose": True,
            }
            print(f"=== Running Unstabilised Failure Baseline ({fail_id}, {args.fail_epochs} epochs) ===")
            fail_res = train_vaegan(train_loader, val_loader, fail_id, fail_cfg, register_ckpt=False)

        # 2. Stabilised AE-GAN / VAE-GAN Run (spectral norm + label smoothing + feature matching + TTUR)
        stable_cfg = {
            "model_type": f"{fig_tag}_scratch_stable",
            "is_vae": is_vae,
            "disc_type": args.disc_type,
            "disc_base_channels": 64,
            "disc_batchnorm": False,
            "use_spectral_norm": True,
            "real_label_smooth": 0.9,
            "latent_dim": args.latent_dim,
            "channels": [32, 64, 128],
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr_g": 2e-4,
            "lr_d": 1e-4,
            "adam_betas": [0.5, 0.999],
            "pixel_loss": "l1",
            "lambda_pixel": 10.0,
            "lambda_feat": 1.0,
            "lambda_adv": 0.05,
            "beta": 1.0 if is_vae else 0.0,
            "kl_warmup_epochs": 5 if is_vae else 0,
            "d_steps_per_g": 1,
            "seed": args.seed,
            "verbose": True,
        }
        print(f"=== Running Stabilised {model_family} ({args.run_id}, d={args.latent_dim}, {args.epochs} epochs) ===")
        stable_res = train_vaegan(train_loader, val_loader, args.run_id, stable_cfg, register_ckpt=True)

        # Figure 7: Stable vs Failed loss & P(real) curves
        if fail_res is not None:
            plot_fig7_stable_vs_failed(
                stable_hist=stable_res["history"],
                stable_label=f"Stable {model_family} ({args.run_id})",
                failed_runs=[(f"Unstabilised Failure ({fail_res['run_id']})", fail_res["history"])],
                out_path=PROJECT_ROOT / "results" / "figures" / f"fig_m2_7_{fig_tag}_losses_and_failures.png",
            )

    # Load best encoder/decoder (discard discriminator after training)
    vg_ckpt = torch.load(str(stable_res["checkpoint_path"]), map_location=device, weights_only=False)
    vg_enc = ConvEncoder(latent_dim=args.latent_dim, channels=(32, 64, 128), is_vae=is_vae).to(device)
    vg_dec = ConvDecoder(latent_dim=args.latent_dim, channels=(32, 64, 128)).to(device)
    vg_enc.load_state_dict(vg_ckpt["encoder_state_dict"])
    vg_dec.load_state_dict(vg_ckpt["decoder_state_dict"])

    # Load Base AE/VAE baseline checkpoint
    if not args.vae_ckpt.exists():
        raise FileNotFoundError(f"Base autoencoder checkpoint not found at {args.vae_ckpt}.")
    vae_ckpt = torch.load(str(args.vae_ckpt), map_location=device, weights_only=False)
    vae_cfg = vae_ckpt.get("config", {})
    vae_latent_dim = int(vae_cfg.get("latent_dim", args.latent_dim))
    base_is_vae = bool(vae_cfg.get("is_vae", is_vae))
    vae_model = ConvAutoencoder(
        latent_dim=vae_latent_dim,
        channels=tuple(vae_cfg.get("channels", (32, 64, 128))),
        is_vae=base_is_vae,
    ).to(device)
    vae_model.load_state_dict(vae_ckpt["model_state_dict"])

    # Extract TRAIN codes ONCE (no augmentation, never VAL/TEST)
    print("=== Extracting TRAIN latent codes & fitting Gaussians (shrinkage) ===")
    z_tr_vg, y_tr_vg = extract_mu_features(vg_enc, train_eval_loader, device)
    z_tr_vg_np, y_tr_np = z_tr_vg.numpy(), y_tr_vg.numpy()
    z_tr_vae, _ = extract_mu_features(vae_model.encoder, train_eval_loader, device)
    z_tr_vae_np = z_tr_vae.numpy()

    g_mu_vg, g_cov_vg = fit_gaussian(z_tr_vg_np, cov_type="shrinkage")
    g_mu_vae, g_cov_vae = fit_gaussian(z_tr_vae_np, cov_type="shrinkage")

    cls_g_vg_100 = fit_class_gaussians(z_tr_vg_np, y_tr_np, num_classes=10, cov_type="shrinkage")
    cls_g_vae_100 = fit_class_gaussians(z_tr_vae_np, y_tr_np, num_classes=10, cov_type="shrinkage")

    # Separate 10%-label-only class Gaussians for Step 5 synthetic data export
    cls_g_vg_10 = fit_class_gaussians(z_tr_vg_np[idx_10], y_tr_np[idx_10], num_classes=10, cov_type="shrinkage")

    # Figure 3: 64 N(0, I) samples vs 64 fitted-Gaussian samples
    n01_64 = generate_prior_samples(vg_dec, args.latent_dim, num_samples=64, seed=args.seed)
    gauss_codes_64 = sample_from_gaussian(g_mu_vg, g_cov_vg, num_samples=64, seed=args.seed)
    gauss_64 = decode_latent_codes(vg_dec, gauss_codes_64, device)
    plot_image_grid_pair(
        n01_64,
        gauss_64,
        f"{model_family}: 64 Decoded N(0, I) Samples",
        f"{model_family}: 64 Fitted-Gaussian Samples",
        PROJECT_ROOT / "results" / "figures" / f"fig_m2_3_{fig_tag}_prior_vs_gaussian.png",
    )

    # Figure 4: Class-conditional sample grids (every class)
    spc_fid = args.fid_samples // 10  # 500 per class => 5,000 total
    vg_cls_imgs, vg_cls_lbls = generate_class_conditional_samples(vg_dec, cls_g_vg_100, spc_fid, device, seed=args.seed)
    vae_cls_imgs, vae_cls_lbls = generate_class_conditional_samples(vae_model.decoder, cls_g_vae_100, spc_fid, device, seed=args.seed)
    plot_class_samples_comparison(
        vae_cls_imgs[:10 * spc_fid],
        vg_cls_imgs[:10 * spc_fid],
        class_names,
        samples_per_class=spc_fid,
        out_path=PROJECT_ROOT / "results" / "figures" / f"fig_m2_4_class_samples_{base_tag}_vs_{fig_tag}.png",
        base_label="Plain VAE" if is_vae else "Chosen AE (Run 3)",
        gan_label="VAE-GAN (Scratch D)" if is_vae else "AE-GAN (Scratch D)",
    )

    # Figure 5: Same VAL images rebuilt by Base AE/VAE vs Discriminator model
    plot_val_rebuilds_comparison(
        vae_model,
        vg_enc,
        vg_dec,
        val_ds,
        class_names,
        device,
        out_path=PROJECT_ROOT / "results" / "figures" / f"fig_m2_5_val_rebuilds_{base_tag}_vs_{fig_tag}.png",
        base_label="Plain VAE" if is_vae else "Chosen AE (Run 3)",
        gan_label="VAE-GAN" if is_vae else "AE-GAN",
    )

    # Figure 6: Copy check (nearest TRAIN image by pixel RMSE in [0, 1])
    sample_idx_cc = np.arange(0, len(vg_cls_imgs), max(1, len(vg_cls_imgs) // 8))[:8]
    nn_res = find_nearest_train_images(vg_cls_imgs[sample_idx_cc], train_imgs_uint8, num_query=8)
    plot_copy_check(
        nn_res,
        out_path=PROJECT_ROOT / "results" / "figures" / f"fig_m2_6_{fig_tag}_copy_check.png",
        title=f"Milestone 2 Figure 6 — {model_family} Copy Check (Generated vs Nearest TRAIN)",
    )

    # Export 10%-label-only synthetic pool for Step 5 (ratio 1: 117 per class = 1,170 total)
    syn_10_imgs, syn_10_lbls = generate_class_conditional_samples(vg_dec, cls_g_vg_10, 117, device, seed=args.seed + 7)
    syn_out = PROJECT_ROOT / "data" / f"m2_{fig_tag}_syn_10pct_only.npz"
    np.savez_compressed(syn_out, X_syn=syn_10_imgs, y_syn=syn_10_lbls, seed=args.seed, source_run_id=args.run_id)
    print(f"Saved 10%-label-only synthetic pool ({syn_10_imgs.shape}) to {syn_out}")

    # FID on 5,000 generated images vs ALL TRAIN (11,700) using ONE shared library
    fid_vae = None
    fid_vg = None
    fid_backend = str(getattr(args, "fid_backend", "torchmetrics")).lower()
    if fid_backend == "torchmetrics":
        fid_lib_desc = "torchmetrics.image.fid.FrechetInceptionDistance(feature=2048, normalize=False) [torch-fidelity]"
    else:
        fid_lib_desc = "torchvision.models.inception_v3 (DEFAULT pool3 2048-D) + scipy.linalg.sqrtm"

    if args.compute_fid:
        print(f"=== Computing FID-{args.fid_samples} vs all {len(train_imgs_uint8)} TRAIN ({fid_backend}) ===")
        if fid_backend == "torchmetrics":
            from torchmetrics.image.fid import FrechetInceptionDistance

            fid_metric = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
            for i in range(0, len(train_imgs_uint8), 128):
                batch = torch.from_numpy(train_imgs_uint8[i:i + 128]).permute(0, 3, 1, 2).to(device)
                fid_metric.update(batch, real=True)
            # Base AE/VAE fake features
            for i in range(0, len(vae_cls_imgs), 128):
                batch = torch.from_numpy(vae_cls_imgs[i:i + 128]).permute(0, 3, 1, 2).to(device)
                fid_metric.update(batch, real=False)
            fid_vae = round(float(fid_metric.compute().item()), 3)
            # Reset fake stats only while keeping real TRAIN stats
            fid_metric.fake_features_sum.zero_()
            fid_metric.fake_features_cov_sum.zero_()
            fid_metric.fake_features_num_samples.zero_()
            for i in range(0, len(vg_cls_imgs), 128):
                batch = torch.from_numpy(vg_cls_imgs[i:i + 128]).permute(0, 3, 1, 2).to(device)
                fid_metric.update(batch, real=False)
            fid_vg = round(float(fid_metric.compute().item()), 3)
        else:
            inc_net = _get_inception_feature_extractor(device)
            real_feats = _extract_inception_features(train_imgs_uint8, inc_net, device, batch_size=64)
            vae_feats = _extract_inception_features(vae_cls_imgs, inc_net, device, batch_size=64)
            vg_feats = _extract_inception_features(vg_cls_imgs, inc_net, device, batch_size=64)
            fid_vae = round(compute_fid_from_features(real_feats, vae_feats), 3)
            fid_vg = round(compute_fid_from_features(real_feats, vg_feats), 3)
        print(f"FID-{args.fid_samples} ({fid_backend}, real=all {len(train_imgs_uint8)} TRAIN): Base = {fid_vae:.3f} | {model_family} = {fid_vg:.3f}")

    # Classifier Agreement (using M1 best non-pretrained C3 & M1 ResNet-18 ceiling as interim judges)
    stats_path = PROJECT_ROOT / "data" / "splits" / "dataset_stats.json"
    c3_ckpt = PROJECT_ROOT / "checkpoints" / "m1_c3_random_init_100pct_best_best.pt"
    r18_ckpt = PROJECT_ROOT / "checkpoints" / "m1_c4_resnet18_100pct_best.pt"
    agree_vae_c3 = evaluate_classifier_agreement(vae_cls_imgs, vae_cls_lbls, c3_ckpt, stats_path, device)
    agree_vg_c3 = evaluate_classifier_agreement(vg_cls_imgs, vg_cls_lbls, c3_ckpt, stats_path, device)
    agree_vae_r18 = evaluate_classifier_agreement(vae_cls_imgs, vae_cls_lbls, r18_ckpt, stats_path, device)
    agree_vg_r18 = evaluate_classifier_agreement(vg_cls_imgs, vg_cls_lbls, r18_ckpt, stats_path, device)

    # Read base baseline training time from M1 run log
    vae_run_json = PROJECT_ROOT / "results" / "runs" / f"{base_run_stem}.json"
    vae_train_time = None
    if vae_run_json.exists():
        vae_train_time = json.loads(vae_run_json.read_text(encoding="utf-8")).get("training_time_sec")

    vg_run_json = PROJECT_ROOT / "results" / "runs" / f"{args.run_id}.json"
    vg_run_data = json.loads(vg_run_json.read_text(encoding="utf-8"))

    vae_val_mse = round(evaluate_val_mse(vae_model.encoder, vae_model.decoder, val_loader, device), 6)
    vg_val_mse = round(evaluate_val_mse(vg_enc, vg_dec, val_loader, device), 6)

    table_2_3 = {
        "fid_samples": args.fid_samples,
        "fid_real_set_size": int(len(train_imgs_uint8)),
        "fid_library": fid_lib_desc,
        "fid_small_sample_note": "FID has positive finite-sample bias when N < 50k; both models are evaluated with identical N=5,000 generated images against ALL 11,700 TRAIN features.",
        "base_model_rationale": (
            "Direct comparison against Team T27's chosen M1 autoencoder (ae_run3_latent256, d=256, deterministic)."
            if not is_vae
            else "Milestone 2 Slide 3 explicitly states that for teams that built a VAE (ae_vae_bonus, d=64), posterior means mu serve as latent codes and Step 4 becomes a VAE-GAN."
        ),
        "agreement_note": "Evaluated with interim M1 classifiers (m1_c3_random_init_100pct_best & m1_c4_resnet18_100pct_best). Re-run agreement once M2 Step 1 best classifier is chosen and downloaded.",
        "copy_check_mean_pixel_rmse": round(float(np.mean([r["pixel_rmse"] for r in nn_res])), 4),
        "copy_check_min_pixel_rmse": round(float(np.min([r["pixel_rmse"] for r in nn_res])), 4),
        "models": [
            {
                "model": base_label,
                "val_recon_mse_0_1": vae_val_mse,
                "fid_5000_vs_train": fid_vae,
                "clf_agreement_m1_c3": round(agree_vae_c3, 4) if agree_vae_c3 is not None else None,
                "clf_agreement_m1_resnet18": round(agree_vae_r18, 4) if agree_vae_r18 is not None else None,
                "training_time_sec": vae_train_time,
                "params_kept": count_parameters(vae_model)["total"],
            },
            {
                "model": f"{model_family} (Scratch {args.disc_type}, {args.run_id}, d={args.latent_dim})",
                "val_recon_mse_0_1": vg_val_mse,
                "fid_5000_vs_train": fid_vg,
                "clf_agreement_m1_c3": round(agree_vg_c3, 4) if agree_vg_c3 is not None else None,
                "clf_agreement_m1_resnet18": round(agree_vg_r18, 4) if agree_vg_r18 is not None else None,
                "training_time_sec": vg_run_data.get("training_time_sec"),
                "params_kept": count_parameters(vg_enc)["total"] + count_parameters(vg_dec)["total"],
                "params_discriminator_discarded": stable_res["metrics"]["params_discriminator"],
            },
        ],
    }

    t23_dir = PROJECT_ROOT / "results" / "tables"
    t23_dir.mkdir(parents=True, exist_ok=True)
    t23_stem = f"m2_table_2_3_generation{table_suffix}"
    (t23_dir / f"{t23_stem}.json").write_text(json.dumps(table_2_3, indent=2), encoding="utf-8")

    with open(t23_dir / f"{t23_stem}.csv", "w", newline="", encoding="utf-8") as f:
        fields = list(table_2_3["models"][0].keys()) + ["params_discriminator_discarded"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in table_2_3["models"]:
            w.writerow(row)

    def _fmt(v: Any, pct: bool = False) -> str:
        if v is None:
            return "—"
        return f"{v * 100:.2f}%" if pct else f"{v}"

    md_lines = [
        "| Generator | VAL Recon MSE `[0,1]` | FID-5000 vs `TRAIN` | Agreement (M1 C3) | Agreement (M1 ResNet-18) | Train Time (s) | Kept Params |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in table_2_3["models"]:
        md_lines.append(
            f"| {m['model']} | {m['val_recon_mse_0_1']:.6f} | {_fmt(m['fid_5000_vs_train'])} "
            f"| {_fmt(m['clf_agreement_m1_c3'], pct=True)} | {_fmt(m['clf_agreement_m1_resnet18'], pct=True)} "
            f"| {_fmt(m['training_time_sec'])} | {m['params_kept']:,} |"
        )
    (t23_dir / f"{t23_stem}.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Table 2.4 (Representation Probe): Frozen Linear Probe on Base vs Discriminator encoder
    print(f"=== Running Representation Probe (Frozen {base_tag} vs {fig_tag} encoder) ===")
    vaegan_probe = evaluate_frozen_linear_probe(vg_enc, train_eval_loader, val_loader, test_loader)
    vae_probe = evaluate_frozen_linear_probe(vae_model.encoder, train_eval_loader, val_loader, test_loader)
    table_2_4 = {
        "base_baseline": {k: round(v, 6) for k, v in vae_probe.items()},
        "disc_model": {k: round(v, 6) for k, v in vaegan_probe.items()},
    }
    p_stem = "m2_table_2_4_vaegan_probe" if is_vae else "m2_table_2_4_aegan_run3_probe"
    (t23_dir / f"{p_stem}.json").write_text(json.dumps(table_2_4, indent=2), encoding="utf-8")
    p_md = [
        "| Frozen Encoder | VAL Top-1 Acc | VAL Macro-F1 | TEST Top-1 Acc | TEST Macro-F1 |",
        "|---|---:|---:|---:|---:|",
        f"| {base_label} | {vae_probe['val_top1_acc']*100:.2f}% | {vae_probe['val_macro_f1']:.4f} | {vae_probe['test_top1_acc']*100:.2f}% | {vae_probe['test_macro_f1']:.4f} |",
        f"| {model_family} (`{args.run_id}`) | {vaegan_probe['val_top1_acc']*100:.2f}% | {vaegan_probe['val_macro_f1']:.4f} | {vaegan_probe['test_top1_acc']*100:.2f}% | {vaegan_probe['test_macro_f1']:.4f} |",
    ]
    (t23_dir / f"{p_stem}.md").write_text("\n".join(p_md) + "\n", encoding="utf-8")
    print(f"=== Done! Generated {t23_stem}, {p_stem}, figures, run logs, and 10% synthetic pool. ===")


def main() -> None:
    parser = argparse.ArgumentParser(description="Hazem M2 Step 4: Scratch Discriminator / AE-GAN & VAE-GAN")
    parser.add_argument("--npz", type=Path, default=PROJECT_ROOT / "data" / "imagenet10_64x64.npz")
    parser.add_argument("--vae-ckpt", type=Path, default=None, help="Base AE/VAE checkpoint (auto-selected by --no-vae if omitted).")
    parser.add_argument("--run-id", type=str, default=None, help="Run ID (auto-selected by --no-vae if omitted).")
    parser.add_argument("--disc-type", choices=["dcgan", "patch"], default="dcgan")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--fail-epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--latent-dim", type=int, default=None, help="Latent dim (64 for VAE, 256 for --no-vae Run 3).")
    parser.add_argument("--fid-samples", type=int, default=5000)
    parser.add_argument("--fid-backend", choices=["torchmetrics", "scipy"], default="torchmetrics")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-vae", dest="is_vae", action="store_false", help="Train deterministic AE + Discriminator against Run 3 (d=256).")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--skip-failure-study", dest="run_failure_study", action="store_false")
    parser.add_argument("--skip-fid", dest="compute_fid", action="store_false")
    parser.set_defaults(is_vae=True, run_failure_study=True, compute_fid=True)
    args = parser.parse_args()

    if args.is_vae:
        if args.vae_ckpt is None:
            args.vae_ckpt = PROJECT_ROOT / "checkpoints" / "ae_vae_bonus_best.pt"
        if args.run_id is None:
            args.run_id = "m2_vaegan_stable"
        if args.latent_dim is None:
            args.latent_dim = 64
    else:
        if args.vae_ckpt is None:
            args.vae_ckpt = PROJECT_ROOT / "checkpoints" / "ae_run3_latent256_best.pt"
        if args.run_id is None:
            args.run_id = "m2_aegan_run3_d256"
        if args.latent_dim is None:
            args.latent_dim = 256

    if not args.npz.exists():
        raise FileNotFoundError(
            f"Dataset archive not found at {args.npz}. "
            "Download imagenet10_64x64.npz from Team T27 Google Drive and place it in data/."
        )
    run_full_m2_step4(args)


if __name__ == "__main__":
    main()
