"""
Milestone 2 — Section 4 (Hazem): Scratch VAE-GAN, Stability Study & Representation Probe.

Implements:
  - PatchDiscriminator: from-scratch convolutional discriminator with Spectral Normalization
    (NO pretrained networks such as VGG or LPIPS are used anywhere).
  - Joint VAE-GAN training:
      * Encoder loss:   L_pixel(x, x_hat) + lambda_feat * L_feat(D(x), D(x_hat)) + beta * KL
      * Generator loss: L_pixel(x, x_hat) + lambda_feat * L_feat(D(x), D(x_hat)) + lambda_adv * L_adv
      * Discriminator:  BCEWithLogitsLoss on real x (label-smoothed), reconstructed x_hat, and prior G(z_p)
  - Stability & failure diagnostics (TTUR, spectral norm, label smoothing, collapse/saturation detection).
  - Representation Probe (Table 2.4): Linear Probe on frozen VAE-GAN encoder mu(x) vs frozen VAE encoder.
  - Prior sample generation & grid plotting for Table 2.3 and downstream synthetic-data experiments.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch.nn.utils import spectral_norm
from torch.utils.data import DataLoader, TensorDataset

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


class PatchDiscriminator(nn.Module):
    """
    From-scratch 64x64x3 convolutional PatchGAN Discriminator with Spectral Normalization.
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


def kl_divergence_per_pixel(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Mean KL divergence normalized by image pixel count (3 * 64 * 64 = 12288)."""
    kl_per_sample = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1)
    return kl_per_sample.mean() / 12288.0


def feature_matching_loss(real_feats: list[torch.Tensor], fake_feats: list[torch.Tensor]) -> torch.Tensor:
    """Mean L2 feature-matching loss across intermediate discriminator layers."""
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
    """Train ConvEncoder + ConvDecoder + PatchDiscriminator jointly from scratch."""
    device = get_device()
    set_seed(int(config.get("seed", 42)))

    latent_dim = int(config.get("latent_dim", 64))
    channels = tuple(config.get("channels", (32, 64, 128)))
    epochs = int(config.get("epochs", 30))
    lr_g = float(config.get("lr_g", 2e-4))
    lr_d = float(config.get("lr_d", 2e-4))
    beta = float(config.get("beta", 1.0))
    kl_warmup_epochs = int(config.get("kl_warmup_epochs", 5))
    lambda_pixel = float(config.get("lambda_pixel", 10.0))
    lambda_feat = float(config.get("lambda_feat", 1.0))
    lambda_adv = float(config.get("lambda_adv", 0.1))
    real_label_val = float(config.get("real_label_smooth", 0.9))
    use_sn = bool(config.get("use_spectral_norm", True))

    encoder = ConvEncoder(latent_dim=latent_dim, channels=channels, is_vae=True).to(device)
    decoder = ConvDecoder(latent_dim=latent_dim, channels=channels).to(device)
    disc = PatchDiscriminator(base_channels=64, use_spectral_norm=use_sn).to(device)

    opt_e = torch.optim.Adam(encoder.parameters(), lr=lr_g, betas=(0.5, 0.999))
    opt_g = torch.optim.Adam(decoder.parameters(), lr=lr_g, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=lr_d, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_val_mse = float("inf")
    best_epoch = 0
    history: list[dict[str, float]] = []
    failure_events: list[dict[str, Any]] = []

    target_ckpt_dir = ckpt_dir if ckpt_dir is not None else (PROJECT_ROOT / "checkpoints")
    target_ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = target_ckpt_dir / f"{run_id}_best.pt"

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        encoder.train()
        decoder.train()
        disc.train()

        kl_scale = beta * min(1.0, epoch / max(1, kl_warmup_epochs))
        sums = {"d_loss": 0.0, "g_loss": 0.0, "e_loss": 0.0, "recon_mse": 0.0, "d_real_acc": 0.0}
        n_batches = 0

        for x, _ in train_loader:
            x = x.to(device, non_blocking=True)
            bs = x.size(0)

            # 1. Encode & decode
            mu, logvar = encoder.encode(x)
            std = torch.exp(0.5 * logvar)
            z = mu + std * torch.randn_like(std)
            x_hat = decoder(z)
            z_prior = torch.randn(bs, latent_dim, device=device)
            x_prior = decoder(z_prior)

            # 2. Update Discriminator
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

            # 3. Update Encoder + Decoder/Generator
            opt_e.zero_grad(set_to_none=True)
            opt_g.zero_grad(set_to_none=True)

            with torch.no_grad():
                _, real_feats = disc(x)
            d_rec_logits_g, rec_feats = disc(x_hat)
            d_prior_logits_g, _ = disc(x_prior)

            l_pixel = F.l1_loss(x_hat, x)
            l_feat = feature_matching_loss(real_feats, rec_feats)
            l_kl = kl_divergence_per_pixel(mu, logvar)
            l_adv = 0.5 * (
                bce(d_rec_logits_g, torch.ones_like(d_rec_logits_g))
                + bce(d_prior_logits_g, torch.ones_like(d_prior_logits_g))
            )

            e_loss = lambda_pixel * l_pixel + lambda_feat * l_feat + kl_scale * l_kl
            g_loss = lambda_pixel * l_pixel + lambda_feat * l_feat + lambda_adv * l_adv

            # Encoder gets gradients from e_loss; Decoder gets gradients from g_loss
            e_loss.backward(retain_graph=True)
            opt_e.step()

            opt_g.zero_grad(set_to_none=True)
            # Recompute decoder forward for clean generator-only backward
            x_hat_g = decoder(z.detach())
            x_prior_g = decoder(z_prior)
            d_rec_g2, rec_feats_g2 = disc(x_hat_g)
            d_prior_g2, _ = disc(x_prior_g)
            l_pixel_g = F.l1_loss(x_hat_g, x)
            l_feat_g = feature_matching_loss(real_feats, rec_feats_g2)
            l_adv_g = 0.5 * (
                bce(d_rec_g2, torch.ones_like(d_rec_g2))
                + bce(d_prior_g2, torch.ones_like(d_prior_g2))
            )
            g_loss_clean = lambda_pixel * l_pixel_g + lambda_feat * l_feat_g + lambda_adv * l_adv_g
            g_loss_clean.backward()
            opt_g.step()

            with torch.no_grad():
                recon_mse = F.mse_loss(x_hat, x).item()
                d_real_acc = (torch.sigmoid(d_real_logits) > 0.5).float().mean().item()

            sums["d_loss"] += float(d_loss.item())
            sums["g_loss"] += float(g_loss_clean.item())
            sums["e_loss"] += float(e_loss.item())
            sums["recon_mse"] += recon_mse
            sums["d_real_acc"] += d_real_acc
            n_batches += 1

        # Validation reconstruction MSE (deterministic mu)
        encoder.eval()
        decoder.eval()
        val_mse_sum = 0.0
        val_count = 0
        with torch.no_grad():
            for vx, _ in val_loader:
                vx = vx.to(device, non_blocking=True)
                vmu, _ = encoder.encode(vx)
                vx_hat = decoder(vmu)
                val_mse_sum += F.mse_loss(vx_hat, vx, reduction="sum").item()
                val_count += vx.numel()
        val_mse = val_mse_sum / max(val_count, 1)

        ep_rec = {
            "epoch": epoch,
            "d_loss": round(sums["d_loss"] / max(n_batches, 1), 6),
            "g_loss": round(sums["g_loss"] / max(n_batches, 1), 6),
            "e_loss": round(sums["e_loss"] / max(n_batches, 1), 6),
            "train_recon_mse": round(sums["recon_mse"] / max(n_batches, 1), 6),
            "val_recon_mse": round(val_mse, 6),
            "d_real_acc": round(sums["d_real_acc"] / max(n_batches, 1), 4),
        }
        history.append(ep_rec)

        if ep_rec["d_real_acc"] > 0.98:
            failure_events.append({"epoch": epoch, "type": "discriminator_saturation", "d_real_acc": ep_rec["d_real_acc"]})

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_epoch = epoch
            torch.save(
                {
                    "encoder_state_dict": encoder.state_dict(),
                    "decoder_state_dict": decoder.state_dict(),
                    "discriminator_state_dict": disc.state_dict(),
                    "config": config,
                    "epoch": epoch,
                    "best_val_mse": best_val_mse,
                    "history": history,
                },
                best_ckpt_path,
            )

    elapsed = time.perf_counter() - t0
    peak_mem_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == "cuda"
        else 0.0
    )

    if fig_dir is not None or (PROJECT_ROOT / "results" / "figures").exists():
        target_fig = (fig_dir if fig_dir is not None else (PROJECT_ROOT / "results" / "figures")) / f"m2_{run_id}_losses.png"
        plot_vaegan_losses(history, target_fig)

    metrics = {
        "best_epoch": best_epoch,
        "best_val_mse": round(best_val_mse, 6),
        "final_d_loss": history[-1]["d_loss"] if history else 0.0,
        "final_g_loss": history[-1]["g_loss"] if history else 0.0,
        "failure_event_count": len(failure_events),
        "params_encoder": count_parameters(encoder)["total"],
        "params_decoder": count_parameters(decoder)["total"],
        "params_discriminator": count_parameters(disc)["total"],
    }

    save_run_record(
        run_id=run_id,
        member="Hazem",
        config=config,
        metrics=metrics,
        session_time_sec=elapsed,
        peak_gpu_memory_mb=peak_mem_mb,
        status="completed",
        extra={"history": history, "failure_events": failure_events, "checkpoint": str(best_ckpt_path)},
        runs_dir=runs_dir,
    )

    if register_ckpt:
        register_checkpoint(
            checkpoint_path=best_ckpt_path,
            checkpoint_id=run_id,
            run_id=run_id,
            member="Hazem",
            milestone="M2",
            model_name="VAE-GAN",
            val_metric_name="val_recon_mse",
            val_metric_value=best_val_mse,
            csv_path=csv_path,
        )

    return {"run_id": run_id, "checkpoint_path": best_ckpt_path, "metrics": metrics, "history": history}


def plot_vaegan_losses(history: list[dict[str, float]], out_path: Path) -> None:
    if not history:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [h["epoch"] for h in history]
    plt.figure(figsize=(8, 4.5))
    plt.plot(epochs, [h["d_loss"] for h in history], label="Discriminator Loss")
    plt.plot(epochs, [h["g_loss"] for h in history], label="Generator Loss")
    plt.plot(epochs, [h["val_recon_mse"] * 100.0 for h in history], label="VAL MSE x100", linestyle="--")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("VAE-GAN Training Dynamics")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


@torch.no_grad()
def extract_mu_features(encoder: ConvEncoder, loader: DataLoader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode images once into frozen posterior mean mu(x) without sampling noise."""
    encoder.eval()
    zs, ys = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        mu, _ = encoder.encode(x)
        zs.append(mu.cpu())
        ys.append(y.cpu())
    return torch.cat(zs, dim=0), torch.cat(ys, dim=0)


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
    """Train a linear probe on cached frozen posterior mean mu(x) (Table 2.4)."""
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
def generate_prior_samples(
    decoder: ConvDecoder,
    latent_dim: int,
    num_samples: int = 64,
    seed: int = 42,
) -> np.ndarray:
    """Sample z ~ N(0, I) and decode to uint8 (N, 64, 64, 3) images."""
    device = get_device()
    set_seed(seed)
    decoder = decoder.to(device).eval()
    out: list[np.ndarray] = []
    remaining = num_samples
    while remaining > 0:
        bs = min(128, remaining)
        z = torch.randn(bs, latent_dim, device=device)
        imgs = (decoder(z).clamp(0.0, 1.0) * 255.0).byte().permute(0, 2, 3, 1).cpu().numpy()
        out.append(imgs)
        remaining -= bs
    return np.concatenate(out, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hazem M2: Scratch VAE-GAN & Table 2.4 Probe")
    parser.add_argument("--npz", type=Path, default=PROJECT_ROOT / "data" / "imagenet10_64x64.npz")
    parser.add_argument("--vae-ckpt", type=Path, default=PROJECT_ROOT / "checkpoints" / "ae_vae_bonus_best.pt")
    parser.add_argument("--run-id", type=str, default="m2_vaegan_run1")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.npz.exists():
        raise FileNotFoundError(
            f"Dataset archive not found at {args.npz}. "
            "Download imagenet10_64x64.npz from Team T27 Google Drive and place it in data/."
        )

    train_ds = NPZImageDataset(args.npz, split="train")
    val_ds = NPZImageDataset(args.npz, split="val")
    test_ds = NPZImageDataset(args.npz, split="test")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    cfg = {
        "model_type": "vaegan_scratch",
        "latent_dim": args.latent_dim,
        "channels": [32, 64, 128],
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr_g": 2e-4,
        "lr_d": 2e-4,
        "beta": 1.0,
        "kl_warmup_epochs": 5,
        "lambda_pixel": 10.0,
        "lambda_feat": 1.0,
        "lambda_adv": 0.1,
        "real_label_smooth": 0.9,
        "use_spectral_norm": True,
        "seed": args.seed,
    }
    res = train_vaegan(train_loader, val_loader, args.run_id, cfg)

    # Table 2.4: Linear Probe on frozen VAE-GAN encoder vs frozen VAE encoder
    ckpt = torch.load(str(res["checkpoint_path"]), map_location="cpu", weights_only=False)
    vaegan_enc = ConvEncoder(latent_dim=args.latent_dim, channels=(32, 64, 128), is_vae=True)
    vaegan_enc.load_state_dict(ckpt["encoder_state_dict"])
    vaegan_probe = evaluate_frozen_linear_probe(vaegan_enc, train_loader, val_loader, test_loader)

    table_2_4: dict[str, Any] = {"vae_gan": vaegan_probe}
    if args.vae_ckpt.exists():
        vae_ckpt = torch.load(str(args.vae_ckpt), map_location="cpu", weights_only=False)
        vae_cfg = vae_ckpt.get("config", {})
        vae_model = ConvAutoencoder(
            latent_dim=int(vae_cfg.get("latent_dim", 64)),
            channels=tuple(vae_cfg.get("channels", (32, 64, 128))),
            is_vae=True,
        )
        vae_model.load_state_dict(vae_ckpt["model_state_dict"])
        table_2_4["vae_baseline"] = evaluate_frozen_linear_probe(vae_model.encoder, train_loader, val_loader, test_loader)

    out_table = PROJECT_ROOT / "results" / "tables" / "table_2_4_vaegan_probe.json"
    out_table.parent.mkdir(parents=True, exist_ok=True)
    out_table.write_text(json.dumps(table_2_4, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
