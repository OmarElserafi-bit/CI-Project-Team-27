"""
Milestone 1 — Step 3A: Latent Space Visualization (t-SNE / UMAP) & Class Overlap Analysis (Team T27)

Pipeline:
1. Loads the trained Autoencoder encoder from a saved checkpoint.
2. Encodes all un-augmented VAL images (~1,300 images) into a (N_val, latent_dim) embedding table.
3. Projects the latent_dim-D vectors to 2D with t-SNE (and UMAP when installed).
4. Plots Figure 4A: 2D latent scatter map coloured by the 10 classes.
5. Quantifies class overlap via k-NN cross-class neighbour counts in full latent space,
   identifies the top overlapping class pairs, and generates Figure 4A-Overlap showing
   closest cross-class VAL image pairs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import DataLoader

from src.autoencoder import ConvAutoencoder
from src.utils import NPZImageDataset, PROJECT_ROOT, get_device, set_seed


@torch.no_grad()
def encode_val_latents(
    checkpoint_path: Path,
    npz_path: Path,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], dict[str, Any]]:
    """Encode all un-augmented VAL images into a (N_val, latent_dim) numpy table."""
    device = get_device()
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]

    model = ConvAutoencoder(
        latent_dim=int(cfg.get("latent_dim", 64)),
        channels=tuple(cfg.get("channels", [32, 64, 128])),
        is_vae=bool(cfg.get("is_vae", False)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    val_ds = NPZImageDataset(npz_path, split="val")
    loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    npz_data = np.load(str(npz_path))
    class_names = [str(c) for c in npz_data["class_names"].tolist()]

    latents = []
    labels = []
    for imgs, y in loader:
        imgs = imgs.to(device)
        mu, _ = model.encode(imgs)  # Always use deterministic latent vector / posterior mean
        latents.append(mu.cpu().numpy())
        labels.append(y.numpy())

    Z_val = np.concatenate(latents, axis=0)
    y_val = np.concatenate(labels, axis=0)
    X_val_uint8 = val_ds.images  # (N_val, 64, 64, 3) uint8
    return Z_val, y_val, X_val_uint8, class_names, cfg


def compute_overlap_analysis(
    Z_val: np.ndarray,
    y_val: np.ndarray,
    class_names: list[str],
    k: int = 10,
) -> dict[str, Any]:
    """
    Measure class overlap in latent space using k-Nearest Neighbours (excluding self).
    For every unordered pair (c1, c2), counts how often samples of c1 have c2 among
    their k nearest latent neighbours (and vice versa).
    """
    n_classes = len(class_names)
    k_eff = min(k + 1, len(Z_val))
    nn_model = NearestNeighbors(n_neighbors=k_eff, metric="euclidean").fit(Z_val)
    dists, indices = nn_model.kneighbors(Z_val)

    # Exclude self (column 0)
    nbr_indices = indices[:, 1:]
    nbr_dists = dists[:, 1:]
    nbr_labels = y_val[nbr_indices]

    # Symmetric cross-class confusion/overlap count matrix
    cross_counts = np.zeros((n_classes, n_classes), dtype=np.int64)
    closest_pair_examples: dict[tuple[int, int], tuple[float, int, int]] = {}

    for i in range(len(Z_val)):
        ci = int(y_val[i])
        for rank in range(nbr_labels.shape[1]):
            cj = int(nbr_labels[i, rank])
            cross_counts[ci, cj] += 1
            if ci != cj:
                pair = (min(ci, cj), max(ci, cj))
                d = float(nbr_dists[i, rank])
                if pair not in closest_pair_examples or d < closest_pair_examples[pair][0]:
                    j = int(nbr_indices[i, rank])
                    closest_pair_examples[pair] = (d, i if ci == pair[0] else j, j if ci == pair[0] else i)

    # Rank unordered class pairs by total mutual cross-class neighbours
    pair_scores = []
    for c1 in range(n_classes):
        for c2 in range(c1 + 1, n_classes):
            mutual = int(cross_counts[c1, c2] + cross_counts[c2, c1])
            ex = closest_pair_examples.get((c1, c2))
            pair_scores.append(
                {
                    "class_a_id": c1,
                    "class_a_name": class_names[c1],
                    "class_b_id": c2,
                    "class_b_name": class_names[c2],
                    "mutual_knn_cross_links": mutual,
                    "closest_val_idx_a": ex[1] if ex else None,
                    "closest_val_idx_b": ex[2] if ex else None,
                    "closest_latent_distance": round(ex[0], 4) if ex else None,
                }
            )

    pair_scores.sort(key=lambda r: r["mutual_knn_cross_links"], reverse=True)
    same_class_purity = float(np.trace(cross_counts) / max(cross_counts.sum(), 1))

    return {
        "k_neighbors": k_eff - 1,
        "overall_latent_knn_purity": round(same_class_purity, 4),
        "top_overlapping_pairs": pair_scores[:5],
    }


def run_latent_map(
    checkpoint_path: Path,
    npz_path: Path,
    out_map_png: Path,
    out_overlap_png: Path,
    out_summary_json: Path,
    seed: int = 42,
) -> dict[str, Any]:
    set_seed(seed)
    Z_val, y_val, X_val_uint8, class_names, cfg = encode_val_latents(checkpoint_path, npz_path)

    # 1. t-SNE 2D projection
    perplexity = min(30.0, max(5.0, (len(Z_val) - 1) / 4.0))
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=seed, init="pca", learning_rate="auto")
    Z_2d_tsne = tsne.fit_transform(Z_val)

    # Optional UMAP projection if umap-learn is installed
    Z_2d_umap = None
    try:
        import umap  # type: ignore

        reducer = umap.UMAP(n_components=2, random_state=seed)
        Z_2d_umap = reducer.fit_transform(Z_val)
    except Exception:
        Z_2d_umap = None

    # 2. Quantify overlapping classes in full latent space
    overlap_info = compute_overlap_analysis(Z_val, y_val, class_names, k=10)

    # 3. Plot Figure 4A: 2D Latent Vector Map (t-SNE, and side-by-side UMAP if available)
    n_panels = 2 if Z_2d_umap is not None else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(7.5 * n_panels, 6.7))
    if n_panels == 1:
        axes = [axes]

    d_dim = int(Z_val.shape[1])
    cmap = plt.get_cmap("tab10")
    projections = [(f"t-SNE ({d_dim} -> 2D)", Z_2d_tsne)]
    if Z_2d_umap is not None:
        projections.append((f"UMAP ({d_dim} -> 2D)", Z_2d_umap))

    for ax, (proj_name, coords) in zip(axes, projections):
        for c, cname in enumerate(class_names):
            mask = y_val == c
            ax.scatter(
                coords[mask, 0],
                coords[mask, 1],
                s=22,
                alpha=0.80,
                color=cmap(c),
                label=f"{c}: {cname}",
                edgecolors="none",
            )
        ax.set_title(f"{proj_name} — VAL Latent Vectors (N={len(Z_val)})", fontweight="bold")
        ax.set_xlabel("Dimension 1")
        ax.set_ylabel("Dimension 2")
        ax.grid(True, alpha=0.2)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        fontsize=8.5,
        frameon=True,
        markerscale=1.4,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle(
        f"Figure 4A: 2D Latent Vector Map ({cfg.get('run_id', 'AE')}, k-NN Purity = {overlap_info['overall_latent_knn_purity']:.1%})",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0.0, 0.09, 1.0, 0.95])
    out_map_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_map_png, dpi=150)
    plt.close(fig)

    # 4. Plot closest cross-class VAL pairs for top 3 overlapping class pairs
    valid_pairs = [p for p in overlap_info["top_overlapping_pairs"] if p["closest_val_idx_a"] is not None][:3]
    if valid_pairs:
        fig2, axes2 = plt.subplots(len(valid_pairs), 2, figsize=(6.8, 2.5 * len(valid_pairs)))
        if len(valid_pairs) == 1:
            axes2 = np.array([axes2])
        for row_i, p in enumerate(valid_pairs):
            idx_a = int(p["closest_val_idx_a"])
            idx_b = int(p["closest_val_idx_b"])
            axes2[row_i, 0].imshow(X_val_uint8[idx_a])
            axes2[row_i, 0].set_title(f"Class {p['class_a_id']}: {p['class_a_name']}", fontsize=9, fontweight="bold")
            axes2[row_i, 0].set_xticks([])
            axes2[row_i, 0].set_yticks([])

            axes2[row_i, 1].imshow(X_val_uint8[idx_b])
            axes2[row_i, 1].set_title(
                f"Class {p['class_b_id']}: {p['class_b_name']} (links={p['mutual_knn_cross_links']})",
                fontsize=9,
                fontweight="bold",
            )
            axes2[row_i, 1].set_xticks([])
            axes2[row_i, 1].set_yticks([])

        fig2.suptitle("Figure 4A-Overlap: Closest VAL Pairs (Overlapping Classes)", fontsize=10.5, fontweight="bold")
        plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
        out_overlap_png.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_overlap_png, dpi=150)
        plt.close(fig2)

    summary = {
        "checkpoint": str(checkpoint_path),
        "val_samples": int(len(Z_val)),
        "latent_dim": int(Z_val.shape[1]),
        "umap_generated": Z_2d_umap is not None,
        **overlap_info,
    }
    out_summary_json.parent.mkdir(parents=True, exist_ok=True)
    out_summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Step 3A: 2D Latent Map (t-SNE / UMAP) & Class Overlap Analysis.")
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "checkpoints" / "ae_run1_default_best.pt")
    parser.add_argument("--npz", type=Path, default=PROJECT_ROOT / "data" / "imagenet10_64x64.npz")
    parser.add_argument("--out-map", type=Path, default=PROJECT_ROOT / "results" / "figures" / "fig4a_latent_map.png")
    parser.add_argument("--out-overlap", type=Path, default=PROJECT_ROOT / "results" / "figures" / "fig4a_overlap_examples.png")
    parser.add_argument("--out-summary", type=Path, default=PROJECT_ROOT / "results" / "tables" / "latent_overlap_summary.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = run_latent_map(
        checkpoint_path=args.checkpoint,
        npz_path=args.npz,
        out_map_png=args.out_map,
        out_overlap_png=args.out_overlap,
        out_summary_json=args.out_summary,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
