"""Milestone 2, Table 2.3 (unified): chosen autoencoder (Run 3) vs autoencoder-with-discriminator (AE-GAN), ONE protocol.

Both generators are scored identically so the two rows are comparable:
  * TRAIN codes encoded once (posterior mean, no augmentation); a full-covariance Gaussian is fitted to ALL TRAIN codes.
  * FID: 5,000 samples from that fitted Gaussian against all 11,700 TRAIN images (torchmetrics, feature 2048); the
    N(0, I) FID is reported as a reference.
  * Agreement: 500 class-conditional samples per class (one Ledoit-Wolf Gaussian per class), judged by the selected
    classifier (SmallEfficientNet64, best VAL macro-F1 of the three).
  * VAL reconstruction error per pixel, training time (from the run JSONs) and a copy check.
Figures 4 and 5 (both generators side by side) are redrawn with the correct labels.

Usage: python -m src.m2_table23_unified --classifier-ckpt checkpoints/m2_effnet_100pct_best.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.autoencoder import ConvAutoencoder
from src.m2_generation import (classifier_agreement, decode, encode_all, fid_against_train, fit_gaussian, load_ae,
                               load_classifier, nearest_train, sample_gaussian, val_recon_mse)
from src.m2_vaegan import plot_class_samples_comparison, plot_val_rebuilds_comparison
from src.utils import NPZImageDataset, PROJECT_ROOT, get_device, set_seed

N_FID, N_PER_CLASS = 5000, 500
FIG_DIR, TAB_DIR = PROJECT_ROOT / "results" / "figures", PROJECT_ROOT / "results" / "tables"


def load_aegan(ckpt: Path, device):
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    d = int(ck["config"]["latent_dim"])
    m = ConvAutoencoder(latent_dim=d, channels=tuple(ck["config"]["channels"]), is_vae=False).to(device)
    m.encoder.load_state_dict(ck["encoder_state_dict"])
    m.decoder.load_state_dict(ck["decoder_state_dict"])
    return m.eval(), ck["config"]


def score(model, train_ds, val_ds, train_x, clf_pack, device, seed):
    """One generator, the shared protocol. Returns metrics plus the class-conditional samples (class-major, HWC)."""
    rng = np.random.default_rng(seed)
    z = encode_all(model, train_ds, device)
    d = z.shape[1]
    mu, L = fit_gaussian(z, "full")
    gen_fitted = decode(model, sample_gaussian(mu, L, N_FID, rng), device)
    gen_prior = decode(model, rng.standard_normal((N_FID, d)), device)
    out = {"val_recon_mse_per_pixel": val_recon_mse(model, val_ds, device)}
    torch.cuda.empty_cache()
    out["fid_fitted_gaussian"] = fid_against_train(gen_fitted, train_x, device)
    out["fid_N0I_reference"] = fid_against_train(gen_prior, train_x, device)
    y = train_ds.labels
    by_class = {}
    for c in range(10):
        mu_c, L_c = fit_gaussian(z[y == c], "ledoit")
        by_class[c] = decode(model, sample_gaussian(mu_c, L_c, N_PER_CLASS, rng), device)
    clf, m, s = clf_pack
    out["classifier_agreement"] = classifier_agreement(clf, m, s, by_class, device)
    sel = torch.cat([by_class[c][:1] for c in range(10)])
    _, dist = nearest_train(sel, train_x, device)
    out["copy_check_rmse_min"], out["copy_check_rmse_mean"] = float(min(dist)), float(np.mean(dist))
    hwc = np.concatenate([by_class[c].permute(0, 2, 3, 1).numpy() for c in range(10)])
    return out, hwc


def write_run_record(table: dict, seed: int) -> Path:
    """results/runs/m2_table23_unified.json: one record for the unified scoring run (slide 41)."""
    from src.utils import save_run_record
    return save_run_record(run_id="m2_table23_unified", member="Hazem", config={"seed": seed, **table["protocol"]},
                           metrics={"chosen_ae_run3": table["chosen_ae_run3"], "aegan_run3": table["aegan_run3"]},
                           session_time_sec=0.0, peak_gpu_memory_mb=0.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ae-ckpt", type=Path, default=PROJECT_ROOT / "checkpoints" / "ae_run3_latent256_best.pt")
    p.add_argument("--aegan-ckpt", type=Path, default=PROJECT_ROOT / "checkpoints" / "m2_aegan_run3_d256_best.pt")
    p.add_argument("--classifier-ckpt", type=Path, required=True)
    p.add_argument("--npz", type=Path, default=PROJECT_ROOT / "data" / "imagenet10_64x64.npz")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--record-only", action="store_true", help="write results/runs/ JSON from the existing table file and exit")
    a = p.parse_args()
    if a.record_only:
        print(write_run_record(json.loads((TAB_DIR / "table_2_3_unified.json").read_text()), a.seed))
        return
    set_seed(a.seed)
    device = get_device()
    train_ds, val_ds = NPZImageDataset(a.npz, "train"), NPZImageDataset(a.npz, "val")
    train_x = torch.from_numpy(train_ds.images).permute(0, 3, 1, 2).float().div(255.0)
    class_names = [str(c) for c in np.load(str(a.npz), allow_pickle=True)["class_names"]]
    clf_pack = load_classifier(a.classifier_ckpt, device)

    ae, _ = load_ae(a.ae_ckpt, device)
    gan, _ = load_aegan(a.aegan_ckpt, device)
    res_ae, imgs_ae = score(ae, train_ds, val_ds, train_x, clf_pack, device, a.seed)
    res_gan, imgs_gan = score(gan, train_ds, val_ds, train_x, clf_pack, device, a.seed)

    for name, rid in (("ae", "ae_run3_latent256"), ("gan", "m2_aegan_run3_d256")):
        rec = json.loads((PROJECT_ROOT / "results" / "runs" / f"{rid}.json").read_text())
        (res_ae if name == "ae" else res_gan)["training_time_sec"] = rec.get("training_time_sec")
    res_gan["params_discriminator_discarded"] = 2764737

    # Figures 4 and 5, both generators side by side, with the right labels
    plot_class_samples_comparison(imgs_ae, imgs_gan, class_names, N_PER_CLASS,
                                  FIG_DIR / "fig_m2_4_class_samples_ae_run3_vs_aegan_run3.png",
                                  base_label="Chosen AE (Run 3)", gan_label="AE-GAN (Scratch D)")
    plot_val_rebuilds_comparison(ae, gan.encoder, gan.decoder, val_ds, class_names, device,
                                 FIG_DIR / "fig_m2_5_val_rebuilds_ae_run3_vs_aegan_run3.png",
                                 base_label="Chosen AE (Run 3)", gan_label="AE-GAN")

    table = {"protocol": {"fid_samples": N_FID, "fid_reference": "all 11,700 TRAIN images",
                          "fid_library": "torchmetrics FrechetInceptionDistance (feature=2048, torch-fidelity)",
                          "fid_samples_from": "global Gaussian fitted to TRAIN codes (full covariance)",
                          "agreement_samples": f"{N_PER_CLASS} per class, per-class Ledoit-Wolf Gaussian",
                          "classifier": a.classifier_ckpt.name, "seed": a.seed},
             "chosen_ae_run3": res_ae, "aegan_run3": res_gan}
    (TAB_DIR / "table_2_3_unified.json").write_text(json.dumps(table, indent=2), encoding="utf-8")
    write_run_record(table, a.seed)
    rows = [("Chosen AE (Run 3, d=256)", res_ae), ("AE-GAN (scratch DCGAN discriminator, d=256)", res_gan)]
    md = ["| Generator | VAL recon MSE `[0,1]` | FID-5000 (fitted Gaussian) | FID-5000 (N(0,I)) | Agreement | Train time (s) |",
          "|---|---:|---:|---:|---:|---:|"]
    for name, r in rows:
        md.append(f"| {name} | {r['val_recon_mse_per_pixel']:.6f} | {r['fid_fitted_gaussian']:.1f} | {r['fid_N0I_reference']:.1f} "
                  f"| {r['classifier_agreement']['overall'] * 100:.2f}% | {r['training_time_sec']:.1f} |")
    (TAB_DIR / "table_2_3_unified.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
