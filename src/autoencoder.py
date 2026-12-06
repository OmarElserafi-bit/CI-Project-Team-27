"""
Milestone 1 — Step 2: Convolutional Autoencoder (Scratch) & Training Pipeline (Team T27)

Architecture:
  Encoder: 64x64x3 -> Conv(32, s=2) -> 32x32x32 -> Conv(64, s=2) -> 16x16x64
                   -> Conv(128, s=2) -> 8x8x128 -> Flatten(8192) -> Linear(8192, latent_dim)
  Decoder: latent_dim -> Linear(latent_dim, 8192) -> Reshape(128, 8, 8)
                   -> ConvTranspose(64, s=2) -> 16x16x64
                   -> ConvTranspose(32, s=2) -> 32x32x32
                   -> ConvTranspose(3,  s=2) -> 64x64x3 -> Sigmoid

Supports:
  - Standard Autoencoder (is_vae=False): deterministic latent bottleneck with per-pixel MSE loss
  - Denoising Autoencoder (denoising=True): Gaussian noise applied to inputs only; clean target reconstruction
  - Variational Autoencoder (is_vae=True): mu & logvar heads, reparameterisation trick, beta * KL
  - Checkpoint saving and session resume with cumulative runtime logging
  - Structured JSON run logging (results/runs/) and SHA-256 checkpoint registry (results/checkpoints.csv)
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
from torch.utils.data import DataLoader

from src.utils import (
    NPZImageDataset,
    PROJECT_ROOT,
    count_parameters,
    get_device,
    register_checkpoint,
    save_run_record,
    set_seed,
)


class ConvEncoder(nn.Module):
    """3-stage strided convolutional encoder (64x64x3 -> 8x8xC3 -> Flatten -> latent_dim)."""

    def __init__(
        self,
        latent_dim: int = 64,
        channels: tuple[int, int, int] = (32, 64, 128),
        is_vae: bool = False,
        use_batchnorm: bool = True,
    ):
        super().__init__()
        c1, c2, c3 = channels
        self.latent_dim = latent_dim
        self.channels = channels
        self.is_vae = is_vae

        def conv_block(in_c: int, out_c: int) -> list[nn.Module]:
            layers: list[nn.Module] = [nn.Conv2d(in_c, out_c, kernel_size=3, stride=2, padding=1)]
            if use_batchnorm:
                layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.ReLU(inplace=True))
            return layers

        self.conv_net = nn.Sequential(
            *conv_block(3, c1),     # 64x64 -> 32x32
            *conv_block(c1, c2),    # 32x32 -> 16x16
            *conv_block(c2, c3),    # 16x16 -> 8x8
            nn.Flatten(),           # 8*8*c3 = 8192 when c3=128
        )
        self.flat_dim = 8 * 8 * c3
        self.fc_mu = nn.Linear(self.flat_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.flat_dim, latent_dim) if is_vae else None

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = self.conv_net(x)
        mu = self.fc_mu(h)
        if not self.is_vae or self.fc_logvar is None:
            return mu, None
        logvar = torch.clamp(self.fc_logvar(h), min=-10.0, max=10.0)
        return mu, logvar

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        return self.encode(x)


class ConvDecoder(nn.Module):
    """Exact architectural mirror of ConvEncoder (latent_dim -> 8x8xC3 -> 64x64x3 in [0, 1])."""

    def __init__(
        self,
        latent_dim: int = 64,
        channels: tuple[int, int, int] = (32, 64, 128),
        use_batchnorm: bool = True,
    ):
        super().__init__()
        c1, c2, c3 = channels
        self.flat_dim = 8 * 8 * c3
        self.fc = nn.Linear(latent_dim, self.flat_dim)

        def deconv_block(in_c: int, out_c: int) -> list[nn.Module]:
            layers: list[nn.Module] = [
                nn.ConvTranspose2d(in_c, out_c, kernel_size=3, stride=2, padding=1, output_padding=1)
            ]
            if use_batchnorm:
                layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.ReLU(inplace=True))
            return layers

        self.deconv_net = nn.Sequential(
            nn.Unflatten(1, (c3, 8, 8)),
            *deconv_block(c3, c2),  # 8x8 -> 16x16
            *deconv_block(c2, c1),  # 16x16 -> 32x32
            nn.ConvTranspose2d(c1, 3, kernel_size=3, stride=2, padding=1, output_padding=1),  # 32x32 -> 64x64
            nn.Sigmoid(),           # Maps output pixels cleanly into [0, 1]
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.deconv_net(self.fc(z))


class ConvAutoencoder(nn.Module):
    """Scratch Convolutional Autoencoder (supports standard AE, Denoising AE, and VAE Bonus)."""

    def __init__(
        self,
        latent_dim: int = 64,
        channels: tuple[int, int, int] = (32, 64, 128),
        is_vae: bool = False,
        use_batchnorm: bool = True,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.is_vae = is_vae
        self.encoder = ConvEncoder(latent_dim=latent_dim, channels=channels, is_vae=is_vae, use_batchnorm=use_batchnorm)
        self.decoder = ConvDecoder(latent_dim=latent_dim, channels=channels, use_batchnorm=use_batchnorm)

    def reparameterise(self, mu: torch.Tensor, logvar: torch.Tensor | None) -> torch.Tensor:
        if not self.is_vae or logvar is None:
            return mu
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        return self.encoder.encode(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        mu, logvar = self.encode(x)
        z = self.reparameterise(mu, logvar)
        x_hat = self.decode(z)
        return x_hat, mu, logvar


def add_gaussian_noise(x: torch.Tensor, sigma: float = 0.1) -> torch.Tensor:
    """Apply additive Gaussian noise to input images only, clamped to [0, 1]."""
    return torch.clamp(x + sigma * torch.randn_like(x), 0.0, 1.0)


def compute_loss(
    x_clean: torch.Tensor,
    x_hat: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor | None,
    beta: float = 0.0,
    is_vae: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fixed reconstruction metric: per-pixel Mean Squared Error (MSE) over [0, 1].
    - Kept identical across all autoencoder runs for fair comparison.
    - When is_vae=True, adds beta * KL_per_pixel.
    """
    recon_mse = F.mse_loss(x_hat, x_clean, reduction="mean")
    if not is_vae or logvar is None:
        return recon_mse, recon_mse.detach(), torch.tensor(0.0, device=x_clean.device)
    kl_per_sample = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1)
    kl_per_pixel = kl_per_sample.mean() / float(x_clean[0].numel())
    total = recon_mse + beta * kl_per_pixel
    return total, recon_mse.detach(), kl_per_pixel.detach()


@torch.no_grad()
def evaluate_ae(
    model: ConvAutoencoder,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate clean reconstruction MSE, KL, negative ELBO (beta=1), and active latent units on VAL."""
    model.eval()
    total_mse = 0.0
    total_kl = 0.0
    total_n = 0
    all_mu = []

    for imgs, _ in loader:
        imgs = imgs.to(device, non_blocking=True)
        x_hat, mu, logvar = model(imgs)
        _, recon_mse, kl_term = compute_loss(imgs, x_hat, mu, logvar, beta=1.0, is_vae=model.is_vae)
        bs = imgs.size(0)
        total_mse += float(recon_mse.item()) * bs
        total_kl += float(kl_term.item()) * bs
        total_n += bs
        all_mu.append(mu.cpu())

    val_mse = total_mse / max(total_n, 1)
    val_kl = total_kl / max(total_n, 1)
    val_mu = torch.cat(all_mu, dim=0)
    dim_vars = torch.var(val_mu, dim=0, unbiased=False)
    active_units = int((dim_vars > 0.01).sum().item())

    return {
        "val_recon_mse": round(val_mse, 6),
        "val_kl_per_pixel": round(val_kl, 6),
        "val_neg_elbo_beta1": round(val_mse + val_kl, 6),
        "active_latent_units": active_units,
        "latent_dim": model.latent_dim,
    }


def plot_training_curves(history: dict[str, list[float]], out_path: Path, title: str) -> None:
    """Plot training and validation reconstruction MSE curves (Figure 2)."""
    epochs = list(range(1, len(history["train_mse"]) + 1))
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(epochs, history["train_mse"], label="TRAIN Recon MSE", linewidth=2.0, color="#2563eb")
    ax.plot(epochs, history["val_mse"], label="VAL Recon MSE", linewidth=2.0, color="#ea580c", linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Reconstruction Error (MSE per pixel)")
    ax.set_title(title, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def plot_val_reconstructions(
    model: ConvAutoencoder,
    val_ds: NPZImageDataset,
    class_names: list[str],
    device: torch.device,
    out_path: Path,
) -> None:
    """Plot original vs. reconstructed VAL images across all 10 classes (Figure 3)."""
    model.eval()
    n_classes = len(class_names)
    fig, axes = plt.subplots(2, n_classes, figsize=(n_classes * 1.55, 3.7))
    for c in range(n_classes):
        idx = int(np.where(val_ds.labels == c)[0][0])
        img_t, _ = val_ds[idx]
        x_in = img_t.unsqueeze(0).to(device)
        x_hat, _, _ = model(x_in)

        orig_np = img_t.permute(1, 2, 0).numpy()
        rec_np = x_hat.squeeze(0).cpu().permute(1, 2, 0).clamp(0, 1).numpy()

        axes[0, c].imshow(orig_np)
        label_str = f"{c}: {class_names[c]}"
        if len(label_str) > 15:
            words = label_str.split(" ")
            mid = max(1, len(words) // 2)
            label_str = " ".join(words[:mid]) + "\n" + " ".join(words[mid:])
        axes[0, c].set_title(label_str, fontsize=8, fontweight="bold")
        axes[0, c].set_xticks([])
        axes[0, c].set_yticks([])

        axes[1, c].imshow(rec_np)
        axes[1, c].set_xticks([])
        axes[1, c].set_yticks([])

    axes[0, 0].set_ylabel("Original\nVAL", fontsize=9, fontweight="bold")
    axes[1, 0].set_ylabel("Rebuilt\nOutput", fontsize=9, fontweight="bold")
    fig.suptitle("Figure 3: Original vs. Reconstructed VAL Images Across All 10 Classes", fontsize=11, fontweight="bold")
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def train_autoencoder(
    config: dict[str, Any],
    npz_path: Path,
    checkpoint_dir: Path,
    resume: bool = True,
    save_figures: bool = True,
    runs_dir: Path | None = None,
    checkpoints_csv: Path | None = None,
) -> dict[str, Any]:
    """Train ConvAutoencoder (with optional resume) and log run record + checkpoint SHA-256."""
    set_seed(int(config.get("seed", 42)))
    device = get_device()

    train_ds = NPZImageDataset(npz_path, split="train")
    val_ds = NPZImageDataset(npz_path, split="val")
    npz_meta = np.load(str(npz_path))
    class_names = [str(c) for c in npz_meta["class_names"].tolist()]

    batch_size = int(config.get("batch_size", 128))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    channels = tuple(config.get("channels", [32, 64, 128]))
    model = ConvAutoencoder(
        latent_dim=int(config.get("latent_dim", 64)),
        channels=channels,
        is_vae=bool(config.get("is_vae", False)),
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config.get("learning_rate", 1e-3)),
        weight_decay=float(config.get("weight_decay", 0.0)),
    )

    run_id = str(config["run_id"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = checkpoint_dir / f"{run_id}_last.pt"
    best_ckpt_path = checkpoint_dir / f"{run_id}_best.pt"

    start_epoch = 0
    best_val_mse = float("inf")
    history: dict[str, list[float]] = {"train_mse": [], "val_mse": [], "val_kl": []}

    if resume and last_ckpt_path.exists():
        state = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        start_epoch = int(state["epoch"]) + 1
        best_val_mse = float(state["best_val_mse"])
        history = state["history"]

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    epochs = int(config.get("epochs", 30))
    denoising = bool(config.get("denoising", False))
    noise_sigma = float(config.get("noise_sigma", 0.1))
    beta_target = float(config.get("beta", 1.0 if model.is_vae else 0.0))
    warmup_epochs = int(config.get("kl_warmup_epochs", 0))

    t0 = time.time()
    for epoch in range(start_epoch, epochs):
        model.train()
        beta_curr = (
            beta_target * min(1.0, (epoch + 1) / max(warmup_epochs, 1))
            if (model.is_vae and warmup_epochs > 0)
            else beta_target
        )
        running_mse = 0.0
        n_seen = 0

        for imgs, _ in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            # Denoising mode corrupts the input only; reconstruction target remains clean
            x_in = add_gaussian_noise(imgs, sigma=noise_sigma) if denoising else imgs
            optimizer.zero_grad(set_to_none=True)
            x_hat, mu, logvar = model(x_in)
            loss, recon_mse, _ = compute_loss(imgs, x_hat, mu, logvar, beta=beta_curr, is_vae=model.is_vae)
            loss.backward()
            optimizer.step()

            bs = imgs.size(0)
            running_mse += float(recon_mse.item()) * bs
            n_seen += bs

        train_mse = running_mse / max(n_seen, 1)
        val_stats = evaluate_ae(model, val_loader, device)
        val_mse = val_stats["val_recon_mse"]

        history["train_mse"].append(round(train_mse, 6))
        history["val_mse"].append(round(val_mse, 6))
        history["val_kl"].append(round(val_stats["val_kl_per_pixel"], 6))

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            torch.save(
                {
                    "run_id": run_id,
                    "epoch": epoch,
                    "config": config,
                    "model_state_dict": model.state_dict(),
                    "best_val_mse": best_val_mse,
                },
                best_ckpt_path,
            )

        torch.save(
            {
                "run_id": run_id,
                "epoch": epoch,
                "config": config,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_mse": best_val_mse,
                "history": history,
            },
            last_ckpt_path,
        )

    session_time = time.time() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0

    # Reload best weights for final VAL evaluation & visualisations
    best_state = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_state["model_state_dict"])
    final_val = evaluate_ae(model, val_loader, device)
    params = count_parameters(model)

    metrics = {
        **final_val,
        "final_train_recon_mse": history["train_mse"][-1] if history["train_mse"] else None,
        "best_epoch": int(best_state["epoch"]) + 1,
        "num_parameters": params["total"],
        "trainable_parameters": params["trainable"],
    }

    run_json = save_run_record(
        run_id=run_id,
        member=str(config.get("member", "Omar")),
        config=config,
        metrics=metrics,
        session_time_sec=session_time,
        peak_gpu_memory_mb=peak_mb,
        extra={"history": history, "best_checkpoint": str(best_ckpt_path)},
        runs_dir=runs_dir,
    )
    sha256 = register_checkpoint(
        checkpoint_path=best_ckpt_path,
        checkpoint_id=f"ckpt_{run_id}",
        run_id=run_id,
        member=str(config.get("member", "Omar")),
        milestone="M1",
        model_name=f"ConvAutoencoder(d={model.latent_dim}, vae={model.is_vae}, denoise={denoising})",
        val_metric_name="val_recon_mse",
        val_metric_value=final_val["val_recon_mse"],
        csv_path=checkpoints_csv,
    )

    if save_figures:
        plot_training_curves(
            history,
            PROJECT_ROOT / "results" / "figures" / f"fig2_{run_id}_curves.png",
            title=f"Figure 2: {run_id} Reconstruction Error Curves (d={model.latent_dim})",
        )
        plot_val_reconstructions(
            model,
            val_ds,
            class_names,
            device,
            PROJECT_ROOT / "results" / "figures" / f"fig3_{run_id}_reconstructions.png",
        )

    return {
        "run_id": run_id,
        "device": str(device),
        "training_time_sec": round(session_time, 3),
        "peak_gpu_memory_mb": round(peak_mb, 2),
        "metrics": metrics,
        "checkpoint_sha256": sha256[:16] + "...",
        "run_record": str(run_json),
    }


def main():
    parser = argparse.ArgumentParser(description="Step 2A: Train Convolutional Autoencoder Run 1 (Default).")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "ae_run1_default.json")
    parser.add_argument("--npz", type=Path, default=PROJECT_ROOT / "data" / "imagenet10_64x64.npz")
    parser.add_argument("--checkpoint-dir", type=Path, default=PROJECT_ROOT / "checkpoints")
    parser.add_argument("--epochs", type=int, default=None, help="Optional override of config epochs")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.epochs is not None:
        config["epochs"] = args.epochs

    summary = train_autoencoder(
        config=config,
        npz_path=args.npz,
        checkpoint_dir=args.checkpoint_dir,
        resume=not args.no_resume,
        save_figures=True,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
