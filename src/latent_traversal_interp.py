"""Step 3B (Mohammed): latent traversals (Fig 4B) and linear interpolations (Fig 4C) with the CHOSEN autoencoder.

Traversal: for a latent number i, value = mean_i + t*std_i for t = -3..+3 (z-score units over VAL latents), all other
numbers kept at the picture's own code. Knobs shown = the 3 highest-variance latent numbers across VAL (a number that
barely varies cannot matter much), each applied to the most typical VAL picture of 4 different classes. Interpolation: z(t) = (1-t)*zA + t*zB between two pictures of DIFFERENT classes; the
picture used for each class is the VAL image whose code is closest to that class's mean code (a typical example).

Usage: python -m src.latent_traversal_interp --checkpoint checkpoints/ae_run3_latent256_best.pt
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.autoencoder import ConvAutoencoder
from src.utils import NPZImageDataset, PROJECT_ROOT, get_device


def load_model(checkpoint, device):
    ck = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = ck["config"]
    m = ConvAutoencoder(latent_dim=int(cfg["latent_dim"]), channels=tuple(cfg["channels"]), is_vae=bool(cfg["is_vae"])).to(device)
    m.load_state_dict(ck["model_state_dict"]); m.eval()
    return m, cfg


@torch.no_grad()
def encode_val(model, ds, device):
    xs, zs = [], []
    for x, _ in DataLoader(ds, batch_size=256):
        xs.append(x); zs.append(model.encode(x.to(device))[0].cpu())  # posterior mean (deterministic)
    return torch.cat(xs), torch.cat(zs)


def _show(ax, img):
    ax.imshow(img.permute(1, 2, 0).clamp(0, 1).numpy()); ax.axis("off")


def typical_index(y, z, c):
    """Index of the VAL picture of class c whose code is closest to that class's mean code (a typical example)."""
    m = (y == c).nonzero().flatten()
    return m[(z[m] - z[m].mean(0)).norm(dim=1).argmin()].item()


@torch.no_grad()
def traversals(model, x, y, z, device, out, class_ids=(0, 2, 4, 9), n_dims=3, ts=(-3, -2, -1, 0, 1, 2, 3), names=None):
    """Rows = (latent number, picture of one class). First column = the original picture, then t = -3..+3."""
    mean, std = z.mean(0), z.std(0)
    dims = torch.argsort(z.var(0), descending=True)[:n_dims].tolist()
    pics = [typical_index(y, z, c) for c in class_ids]
    fig, axes = plt.subplots(n_dims * len(pics), len(ts) + 1, figsize=(1.3 * (len(ts) + 1), 1.3 * n_dims * len(pics)))
    r = 0
    for d in dims:
        for c, i in zip(class_ids, pics):
            _show(axes[r, 0], x[i])
            lab = f"z{d}\n{names[c] if names else c}"
            axes[r, 0].text(-0.1, 0.5, lab, transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=7)
            for k, t in enumerate(ts):
                v = z[i].clone(); v[d] = mean[d] + t * std[d]
                _show(axes[r, k + 1], model.decode(v[None].to(device))[0].cpu())
                if r == 0:
                    axes[r, k + 1].set_title(f"{t:+d}", fontsize=8)
            if r == 0:
                axes[r, 0].set_title("original", fontsize=8)
            r += 1
    out.parent.mkdir(parents=True, exist_ok=True); fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    return dims


@torch.no_grad()
def interpolations(model, x, y, z, device, out, class_names, pairs=((2, 3), (0, 1), (4, 9)), steps=7):
    fig, axes = plt.subplots(len(pairs), steps, figsize=(1.5 * steps, 1.7 * len(pairs)))
    axes = np.atleast_2d(axes)
    for r, (ca, cb) in enumerate(pairs):
        idx = []
        for c in (ca, cb):
            m = (y == c).nonzero().flatten()
            centre = z[m].mean(0)
            idx.append(m[(z[m] - centre).norm(dim=1).argmin()].item())  # most typical picture of the class
        for k, t in enumerate(np.linspace(0, 1, steps)):
            zt = (1 - t) * z[idx[0]] + t * z[idx[1]]
            _show(axes[r, k], model.decode(zt[None].float().to(device))[0].cpu())
            if r == 0:
                axes[r, k].set_title(f"t={t:.2f}", fontsize=8)
        axes[r, 0].text(-0.1, 0.5, f"{class_names[ca]}\n→ {class_names[cb]}", transform=axes[r, 0].transAxes,
                        ha="right", va="center", fontsize=7)
    out.parent.mkdir(parents=True, exist_ok=True); fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--npz", type=str, default=str(PROJECT_ROOT / "data" / "imagenet10_64x64.npz"))
    a = ap.parse_args()
    device = get_device()
    model, cfg = load_model(a.checkpoint, device)
    ds = NPZImageDataset(a.npz, split="val")
    names = [str(c) for c in np.load(a.npz)["class_names"].tolist()]
    x, z = encode_val(model, ds, device)
    y = torch.from_numpy(ds.labels)
    figs = PROJECT_ROOT / "results" / "figures"
    dims = traversals(model, x, torch.from_numpy(ds.labels), z, device, figs / "fig4b_traversals.png", names=names)
    interpolations(model, x, y, z, device, figs / "fig4c_interpolations.png", names)
    print(f"model {cfg['run_id']}: traversal latent numbers {dims}; saved fig4b_traversals.png, fig4c_interpolations.png")


if __name__ == "__main__":
    main()
