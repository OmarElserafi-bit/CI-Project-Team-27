"""Milestone 2, Step 3 (Mohammed): new images from the CHOSEN autoencoder, no new training (Slides 20-27, Table 2.3).

Method (exactly as the slides):
  1. Encode every TRAIN image once, WITHOUT augmentation, with the chosen encoder (posterior mean).
  2. Fit a Gaussian (mean mu, covariance Sigma) to the TRAIN codes. Never VAL or TEST.
  3. Draw z = mu + L eps with Sigma = L L^T (Cholesky) and eps ~ N(0, I); decode z -> a new image.
  4. Contrast: decode z ~ N(0, I) directly (it lands far from the real codes, so it gives noise).
  5. Class-conditional: one Gaussian per class (TRAIN codes of that class). With ~1,170 codes per class a FULL covariance is
     only reliable up to a latent size of about 128, so for larger latent sizes a Ledoit-Wolf shrinkage covariance is used
     (--class-cov to override: full | diag | ledoit | auto).
  6. Evaluation: FID against TRAIN with 5,000 generated images (torchmetrics / torch-fidelity), classifier agreement
     (share of class-conditional samples that the best classifier assigns to the requested class), and a copy check
     (nearest TRAIN image and its distance for selected samples), plus VAL reconstruction error per pixel.

Figures: Fig 3 (64 N(0,I) samples beside 64 fitted-Gaussian samples), Fig 4 (samples of every class), Fig 5 (rebuilds of fixed
VAL images), Fig 6 (copy check). The same functions take any decoder, so the autoencoder-with-discriminator can reuse them.

Usage: python -m src.m2_generation --checkpoint checkpoints/ae_run3_latent256_best.pt [--classifier-ckpt checkpoints/<best>.pt]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.covariance import LedoitWolf
from torch.utils.data import DataLoader

from src.autoencoder import ConvAutoencoder
from src.utils import NPZImageDataset, PROJECT_ROOT, get_device, set_seed

FIG_DIR = PROJECT_ROOT / "results" / "figures"
TAB_DIR = PROJECT_ROOT / "results" / "tables"
N_FID = 5000          # Slide 27: FID with 5,000 generated images
N_PER_CLASS = 500     # class-conditional samples per class (10 x 500 = 5,000, used for classifier agreement)
EPS_JITTER = 1e-6


def load_ae(checkpoint: Path, device):
    ck = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = ck["config"]
    m = ConvAutoencoder(latent_dim=int(cfg["latent_dim"]), channels=tuple(cfg["channels"]), is_vae=bool(cfg["is_vae"])).to(device)
    m.load_state_dict(ck["model_state_dict"])
    m.eval()
    return m, cfg


@torch.no_grad()
def encode_all(model, ds, device, bs=256):
    """Codes of every picture, once, no augmentation (the dataset returns plain [0,1] tensors)."""
    zs = []
    for x, _ in DataLoader(ds, batch_size=bs):
        zs.append(model.encode(x.to(device))[0].cpu())
    return torch.cat(zs).numpy().astype(np.float64)


def fit_gaussian(z: np.ndarray, kind: str = "full"):
    """Return (mu, L) with Sigma = L L^T. kind: full | diag | ledoit."""
    mu = z.mean(0)
    if kind == "full":
        cov = np.cov(z, rowvar=False)
    elif kind == "diag":
        cov = np.diag(z.var(0, ddof=1))
    elif kind == "ledoit":
        cov = LedoitWolf().fit(z).covariance_
    else:
        raise ValueError(kind)
    cov = cov + EPS_JITTER * np.eye(cov.shape[0])
    return mu, np.linalg.cholesky(cov)


def sample_gaussian(mu, L, n, rng):
    eps = rng.standard_normal((n, mu.shape[0]))
    return mu + eps @ L.T            # z = mu + L eps, one row per sample


@torch.no_grad()
def decode(model, z: np.ndarray, device, bs=256):
    out = []
    for i in range(0, len(z), bs):
        zb = torch.from_numpy(z[i:i + bs]).float().to(device)
        out.append(model.decoder(zb).clamp(0, 1).cpu())
    return torch.cat(out)            # (N,3,64,64) in [0,1]


def _grid(ax_imgs, rows, cols, path, title=None, labels=None, size=1.0):
    fig, axes = plt.subplots(rows, cols, figsize=(size * cols, size * rows + (0.4 if title else 0)))
    for k, ax in enumerate(np.array(axes).reshape(-1)):
        ax.axis("off")
        if k < len(ax_imgs):
            ax.imshow(ax_imgs[k].permute(1, 2, 0).numpy())
    if labels:
        for r, lab in enumerate(labels):
            np.array(axes).reshape(rows, cols)[r, 0].text(-0.1, 0.5, lab, transform=np.array(axes).reshape(rows, cols)[r, 0].transAxes,
                                                           ha="right", va="center", fontsize=7)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig3_prior_vs_fitted(model, mu, L, device, rng, path):
    d = mu.shape[0]
    bad = decode(model, rng.standard_normal((64, d)), device)
    good = decode(model, sample_gaussian(mu, L, 64, rng), device)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6))
    for ax, imgs, t in zip(axes, (bad, good), ("64 samples z ~ N(0, I)", "64 samples from the Gaussian fitted to TRAIN codes")):
        grid = imgs.view(8, 8, 3, 64, 64).permute(0, 3, 1, 4, 2).reshape(8 * 64, 8 * 64, 3).numpy()
        ax.imshow(grid)
        ax.set_title(t, fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig4_class_samples(samples_by_class, class_names, path, per_row=8, title="Class-conditional samples (autoencoder)"):
    rows = len(samples_by_class)
    imgs = [samples_by_class[c][i] for c in range(rows) for i in range(per_row)]
    _grid(imgs, rows, per_row, path, title=title, labels=[f"{c}: {class_names[c]}" for c in range(rows)], size=1.0)


def fig5_val_rebuilds(model, val_ds, idx, device, path, title="VAL rebuilds (autoencoder)"):
    x = torch.stack([val_ds[i][0] for i in idx])
    with torch.no_grad():
        r = model(x.to(device))
        r = (r[0] if isinstance(r, tuple) else r).clamp(0, 1).cpu()
    imgs = [t for pair in zip(x, r) for t in pair]
    _grid(imgs, len(idx) // 5, 10, path, title=f"{title}: original | rebuild (pairs)", size=0.9)


def nearest_train(gen: torch.Tensor, train_x: torch.Tensor, device):
    """Index of the nearest TRAIN image (pixel-space RMSE in [0,1]) and that distance, for each generated image."""
    tr = train_x.to(device).flatten(1)
    idxs, ds = [], []
    for g in gen:
        d = ((tr - g.to(device).flatten()[None]) ** 2).mean(1).sqrt()
        v, i = d.min(0)
        idxs.append(int(i)); ds.append(float(v))
    return idxs, ds


def fig6_copy_check(gen, train_x, device, path, n=10):
    idxs, ds = nearest_train(gen[:n], train_x, device)
    fig, axes = plt.subplots(2, n, figsize=(1.3 * n, 3.0))
    for k in range(n):
        axes[0, k].imshow(gen[k].permute(1, 2, 0).numpy())
        axes[1, k].imshow(train_x[idxs[k]].permute(1, 2, 0).numpy())
        axes[0, k].set_title(f"d={ds[k]:.3f}", fontsize=7)
        axes[0, k].axis("off"); axes[1, k].axis("off")
    axes[0, 0].text(-0.15, 0.5, "generated", transform=axes[0, 0].transAxes, ha="right", va="center", fontsize=7)
    axes[1, 0].text(-0.15, 0.5, "nearest TRAIN", transform=axes[1, 0].transAxes, ha="right", va="center", fontsize=7)
    fig.suptitle("Copy check: distance = pixel RMSE in [0,1]; near 0 would mean a copy", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return ds


def fid_against_train(gen: torch.Tensor, train_x: torch.Tensor, device) -> float:
    from torchmetrics.image.fid import FrechetInceptionDistance
    fid = FrechetInceptionDistance(feature=2048, normalize=True).to(device)
    for i in range(0, len(train_x), 50):       # small batches: the 299x299 Inception pass is heavy on a 6 GB GPU
        fid.update(train_x[i:i + 50].to(device), real=True)
    for i in range(0, len(gen), 50):
        fid.update(gen[i:i + 50].to(device), real=False)
    out = float(fid.compute())
    del fid
    torch.cuda.empty_cache()
    return out


def load_classifier(ckpt_path: Path, device):
    """Load a trained classifier checkpoint: Milestone 2 SmallResNet64 / SmallEfficientNet64, or a Milestone 1 EncoderClassifier.

    Returns (model, mean, std); generated images are normalised with the TRAIN-only channel statistics, like the classifier's own
    evaluation pipeline."""
    from src.classifiers_end2end import load_channel_stats
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ck.get("config", {})
    if cfg.get("architecture") == "SmallResNet64":
        from src.m2_resnet import SmallResNet64
        clf = SmallResNet64(num_classes=int(cfg.get("num_classes", 10)), channels=tuple(cfg.get("channels", (32, 64, 128, 256))),
                            blocks_per_stage=tuple(cfg.get("blocks_per_stage", (2, 2, 2, 2))), dropout=float(cfg.get("dropout", 0.0)))
    elif cfg.get("architecture") in ("SmallEfficientNet64", "effnet"):
        from src.m2_effnet import DEFAULT_STAGE_SPECS, SmallEfficientNet64
        clf = SmallEfficientNet64(num_classes=int(cfg.get("num_classes", 10)), stem_channels=int(cfg.get("stem_channels") or 32),
                                  head_channels=int(cfg.get("head_channels") or 320), stage_specs=cfg.get("stage_specs") or DEFAULT_STAGE_SPECS,
                                  dropout=float(cfg.get("dropout", 0.1)))
    else:
        from src.classifiers_end2end import EncoderClassifier
        from src.autoencoder import ConvEncoder
        d = int(cfg.get("latent_dim", 256))
        enc = ConvEncoder(latent_dim=d, channels=tuple(cfg.get("channels", (32, 64, 128))), is_vae=False)
        clf = EncoderClassifier(enc, latent_dim=d, head_type=cfg.get("head_type", "mlp"),
                                hidden_dim=int(cfg.get("hidden_dim", 128)), dropout=float(cfg.get("dropout", 0.2)))
    clf.load_state_dict(ck["model_state_dict"])
    clf.to(device).eval()
    mean, std = load_channel_stats(PROJECT_ROOT / "data" / "imagenet10_64x64.npz")
    return clf, torch.tensor(mean, device=device).view(1, 3, 1, 1), torch.tensor(std, device=device).view(1, 3, 1, 1)


@torch.no_grad()
def classifier_agreement(clf, mean, std, samples_by_class, device) -> dict:
    ok = {}
    for c, imgs in samples_by_class.items():
        preds = []
        for i in range(0, len(imgs), 64):
            x = (imgs[i:i + 64].to(device) - mean) / std
            preds.append(clf(x).argmax(1).cpu())
        ok[c] = float((torch.cat(preds) == c).float().mean())
    return {"overall": float(np.mean(list(ok.values()))), "per_class": ok}


@torch.no_grad()
def val_recon_mse(model, val_ds, device) -> float:
    se, n = 0.0, 0
    for x, _ in DataLoader(val_ds, batch_size=256):
        x = x.to(device)
        r = model(x)
        r = r[0] if isinstance(r, tuple) else r
        se += float(((r - x) ** 2).sum()); n += x.numel()
    return se / n


def write_run_record(res: dict, tag: str, seed: int) -> Path:
    """results/runs/m2_<tag>_generation.json: one record per generation run (slide 41)."""
    from src.utils import save_run_record
    config = {"seed": seed, "checkpoint": res["checkpoint"], "latent_dim": res["latent_dim"], "global_cov": res["global_cov"],
              "class_cov": res["class_cov"], "n_generated_for_fid": res["n_generated_for_fid"],
              "fid_library": "torchmetrics FrechetInceptionDistance (feature=2048) vs all TRAIN images",
              "classifier_ckpt": res.get("classifier_ckpt")}
    metrics = {k: res[k] for k in ("val_recon_mse_per_pixel", "fid_fitted_gaussian", "fid_N0I_reference", "classifier_agreement",
                                   "copy_check_rmse_selected", "ae_training_time_sec") if k in res}
    return save_run_record(run_id=f"m2_{tag}_generation", member="Mohammed", config=config, metrics=metrics,
                           session_time_sec=float(res.get("generation_seconds", 0.0)), peak_gpu_memory_mb=0.0)


def main():
    p = argparse.ArgumentParser(description="Milestone 2 Step 3: generate new images from the chosen autoencoder (Gaussian fitted to TRAIN codes)")
    p.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "checkpoints" / "ae_run3_latent256_best.pt")
    p.add_argument("--npz", type=Path, default=PROJECT_ROOT / "data" / "imagenet10_64x64.npz")
    p.add_argument("--classifier-ckpt", type=Path, default=None, help="best classifier checkpoint (skip classifier agreement if omitted)")
    p.add_argument("--class-cov", default="auto", choices=["auto", "full", "diag", "ledoit"])
    p.add_argument("--n-fid", type=int, default=N_FID)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag", default="ae")
    p.add_argument("--record-only", action="store_true", help="write results/runs/ JSON from the existing table file and exit")
    a = p.parse_args()
    if a.record_only:
        print(write_run_record(json.loads((TAB_DIR / f"table_2_3_generation_{a.tag}.json").read_text()), a.tag, a.seed))
        return

    set_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = get_device()
    FIG_DIR.mkdir(parents=True, exist_ok=True); TAB_DIR.mkdir(parents=True, exist_ok=True)

    model, cfg = load_ae(a.checkpoint, device)
    d = int(cfg["latent_dim"])
    train_ds, val_ds = NPZImageDataset(a.npz, "train"), NPZImageDataset(a.npz, "val")
    y_tr = train_ds.labels
    class_names = list(np.load(str(a.npz), allow_pickle=True)["class_names"])
    train_x = torch.from_numpy(train_ds.images).permute(0, 3, 1, 2).float().div(255.0)

    t0 = time.time()
    z_tr = encode_all(model, train_ds, device)                       # step 1: encode TRAIN once, no augmentation
    mu, L = fit_gaussian(z_tr, "full")                               # global Gaussian: 11,700 codes >> d, full covariance
    fig3_prior_vs_fitted(model, mu, L, device, rng, FIG_DIR / f"fig_m2_3_prior_vs_fitted_{a.tag}.png")

    class_kind = a.class_cov if a.class_cov != "auto" else ("full" if d <= 128 else "ledoit")
    samples_by_class, class_gauss = {}, {}
    for c in range(10):
        class_gauss[c] = fit_gaussian(z_tr[y_tr == c], class_kind)
        samples_by_class[c] = decode(model, sample_gaussian(*class_gauss[c], N_PER_CLASS, rng), device)
    fig4_class_samples(samples_by_class, class_names, FIG_DIR / f"fig_m2_4_class_samples_{a.tag}.png")

    # fixed VAL pictures (the first 5 of each of the first 2... -> 10 classes x 1 + 10 more): same indices for every generator
    yv = val_ds.labels
    val_idx = [int(np.nonzero(yv == c)[0][k]) for k in range(5) for c in range(10)][:50]
    json.dump(val_idx, open(TAB_DIR / "m2_fig5_val_indices.json", "w"))
    fig5_val_rebuilds(model, val_ds, val_idx[:30], device, FIG_DIR / f"fig_m2_5_val_rebuilds_{a.tag}.png")

    gen_fitted = decode(model, sample_gaussian(mu, L, a.n_fid, rng), device)
    gen_prior = decode(model, rng.standard_normal((a.n_fid, d)), device)
    sel = torch.cat([samples_by_class[c][:1] for c in range(10)])
    copy_d = fig6_copy_check(sel, train_x, device, FIG_DIR / f"fig_m2_6_copy_check_{a.tag}.png")

    res = {"checkpoint": str(a.checkpoint.relative_to(PROJECT_ROOT)) if a.checkpoint.is_relative_to(PROJECT_ROOT) else str(a.checkpoint),
           "latent_dim": d, "global_cov": "full", "class_cov": class_kind, "n_generated_for_fid": a.n_fid,
           "val_recon_mse_per_pixel": val_recon_mse(model, val_ds, device), "copy_check_rmse_selected": copy_d}
    torch.cuda.empty_cache()
    try:
        res["fid_fitted_gaussian"] = fid_against_train(gen_fitted, train_x, device)
        res["fid_N0I_reference"] = fid_against_train(gen_prior, train_x, device)
    except Exception as e:            # e.g. Inception weights cannot be downloaded offline
        res["fid_error"] = repr(e)
    if a.classifier_ckpt is not None:
        clf, m, s = load_classifier(a.classifier_ckpt, device)
        res["classifier_agreement"] = classifier_agreement(clf, m, s, samples_by_class, device)
        res["classifier_ckpt"] = a.classifier_ckpt.name
    run_json = PROJECT_ROOT / "results" / "runs" / f"{cfg.get('run_id', '')}.json"
    if run_json.exists():
        res["ae_training_time_sec"] = json.loads(run_json.read_text()).get("training_time_sec")
    res["generation_seconds"] = round(time.time() - t0, 1)
    out = TAB_DIR / f"table_2_3_generation_{a.tag}.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    write_run_record(res, a.tag, a.seed)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
