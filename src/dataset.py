"""
Milestone 1 — Step 1: 10-Class 64x64 RGB ImageNet Dataset Builder & Splits (Team T27)

Responsibilities:
- Extracts only the team's 10 assigned ILSVRC-2012 classes (from configs/assignment_card.json)
- Converts Grayscale (L), CMYK, Palette (P), and RGBA images to 3-channel RGB; logs every
  converted or rejected file with its reason
- Deterministic preprocessing: center-crop to largest centered square, then Bicubic resize to 64x64
- Verifies class balance across all 10 classes
- Creates deterministic stratified splits:
    * TRAIN (90% of training images per class, ~11,700 images)
    * VAL   (10% of training images per class, ~1,300 images)
    * TEST  (50 official ILSVRC-2012 validation images per class = 500 images)
    * TRAIN_10PCT (fixed-seed 10% class-stratified subset of TRAIN for label-efficiency studies)
- Packs arrays into a single compact archive: data/imagenet10_64x64.npz (<200 MB)
- Saves split index JSON files in data/splits/
- Generates Table 1.1 (results/tables/table_1_1_dataset.csv) and Figure 1 (results/figures/fig1_class_examples.png)
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from sklearn.model_selection import StratifiedShuffleSplit


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_assignment_card(card_path: Path) -> dict[str, Any]:
    with open(card_path, "r", encoding="utf-8") as f:
        card = json.load(f)
    assert len(card["classes"]) == 10, "Assignment card must contain exactly 10 classes."
    return card


def center_crop_and_resize(img: Image.Image, target_size: int = 64) -> Image.Image:
    """
    Deterministic preprocessing (documented for Report Section 'Data and splits'):
    1. Center-crop to largest centered square (preserves aspect ratio without distortion).
    2. Resize to target_size x target_size using Bicubic interpolation.
    """
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    cropped = img.crop((left, top, left + side, top + side))
    return cropped.resize((target_size, target_size), resample=Image.Resampling.BICUBIC)


def process_image_file(
    img_path: Path, target_size: int = 64
) -> tuple[np.ndarray | None, str, str | None]:
    """
    Load one image, convert non-RGB modes (Grayscale/CMYK/RGBA/P) to RGB,
    center-crop and resize to (64, 64, 3) uint8.

    Returns:
        (rgb_array_or_None, original_mode, rejection_reason_or_None)
    """
    try:
        with Image.open(img_path) as im:
            im.load()
            orig_mode = im.mode
            if im.width < 8 or im.height < 8:
                return None, orig_mode, f"image_too_small_{im.width}x{im.height}"
            if orig_mode != "RGB":
                im = im.convert("RGB")
            im = center_crop_and_resize(im, target_size=target_size)
            arr = np.asarray(im, dtype=np.uint8)
            if arr.shape != (target_size, target_size, 3):
                return None, orig_mode, f"unexpected_shape_{arr.shape}"
            return arr, orig_mode, None
    except Exception as exc:
        return None, "UNREADABLE", f"decode_error:{type(exc).__name__}"


def parse_kaggle_val_solution(solution_csv: Path, wnid_to_local: dict[str, int]) -> dict[str, int]:
    """
    Parse Kaggle's LOC_val_solution.csv mapping ImageId -> local_label (0..9)
    for validation images belonging to the team's 10 assigned WordNet IDs.
    """
    val_map: dict[str, int] = {}
    with open(solution_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            image_id = row["ImageId"].strip()
            pred_str = row["PredictionString"].strip()
            if not pred_str:
                continue
            wnid = pred_str.split()[0]
            if wnid in wnid_to_local:
                val_map[image_id] = wnid_to_local[wnid]
    return val_map


def collect_from_filesystem(
    raw_root: Path,
    card: dict[str, Any],
    source_mode: str = "kaggle",
) -> tuple[list[tuple[Path, int, str]], list[tuple[Path, int, str]]]:
    """
    Collect deterministic sorted lists of (image_path, local_label, rel_id)
    for raw TRAINVAL images and official TEST (ILSVRC-2012 val) images.
    """
    wnid_to_local = {c["wnid"]: int(c["local_label"]) for c in card["classes"]}
    trainval_items: list[tuple[Path, int, str]] = []
    test_items: list[tuple[Path, int, str]] = []

    if source_mode == "kaggle":
        train_dir = raw_root / "ILSVRC" / "Data" / "CLS-LOC" / "train"
        val_dir = raw_root / "ILSVRC" / "Data" / "CLS-LOC" / "val"
        val_sol_csv = raw_root / "LOC_val_solution.csv"
    else:
        train_dir = raw_root / "train"
        val_dir = raw_root / "val"
        val_sol_csv = raw_root / "LOC_val_solution.csv"

    # 1. Collect training images per assigned WordNet ID
    for cls_info in card["classes"]:
        wnid = cls_info["wnid"]
        local_label = int(cls_info["local_label"])
        cls_dir = train_dir / wnid
        if not cls_dir.exists():
            raise FileNotFoundError(
                f"Expected class folder not found: {cls_dir}. "
                f"Check --raw-root and your assignment card WordNet IDs."
            )
        files = sorted(
            [p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpeg", ".jpg", ".png"}]
        )
        for p in files:
            trainval_items.append((p, local_label, f"{wnid}/{p.name}"))

    # 2. Collect official ILSVRC-2012 validation images -> our TEST split (50/class = 500)
    if (val_dir / card["classes"][0]["wnid"]).exists():
        # Already organized into val/<wnid>/*.JPEG
        for cls_info in card["classes"]:
            wnid = cls_info["wnid"]
            local_label = int(cls_info["local_label"])
            cls_dir = val_dir / wnid
            files = sorted(
                [p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpeg", ".jpg", ".png"}]
            )
            for p in files:
                test_items.append((p, local_label, f"val/{wnid}/{p.name}"))
    elif val_sol_csv.exists():
        val_map = parse_kaggle_val_solution(val_sol_csv, wnid_to_local)
        for img_id in sorted(val_map.keys()):
            local_label = val_map[img_id]
            img_path = val_dir / f"{img_id}.JPEG"
            if not img_path.exists():
                img_path = val_dir / f"{img_id}.jpg"
            if img_path.exists():
                test_items.append((img_path, local_label, f"val/{img_path.name}"))
    else:
        raise FileNotFoundError(
            f"Could not find validation labels. Expected either {val_dir}/<wnid>/ folders "
            f"or {val_sol_csv}."
        )

    return trainval_items, test_items


def create_synthetic_raw_dataset(
    temp_raw_root: Path,
    card: dict[str, Any],
    trainval_per_class: int = 120,
    test_per_class: int = 50,
    seed: int = 42,
) -> Path:
    """
    Generate a small synthetic 10-class raw dataset on disk (including intentional
    Grayscale, CMYK, non-square, and 1 corrupt image) for automated pipeline testing.
    """
    rng = np.random.default_rng(seed)
    train_root = temp_raw_root / "train"
    val_root = temp_raw_root / "val"

    # Distinct visual palettes and geometric motifs per class so Autoencoder & t-SNE show real clusters!
    palettes = [
        (30, 120, 220),   # 0: ocean blue
        (220, 70, 50),    # 1: crimson red
        (45, 175, 80),    # 2: forest green
        (235, 185, 35),   # 3: golden yellow
        (145, 70, 200),   # 4: violet
        (35, 185, 190),   # 5: teal
        (235, 120, 40),   # 6: orange
        (165, 115, 75),   # 7: brown
        (215, 95, 165),   # 8: magenta
        (95, 115, 130),   # 9: slate
    ]

    def make_class_image(cls_idx: int, sample_idx: int, is_test: bool) -> Image.Image:
        # Varying aspect ratios to verify center-crop + resize works properly
        w = int(rng.integers(72, 112))
        h = int(rng.integers(72, 112))
        base_r, base_g, base_b = palettes[cls_idx]
        # Subtle per-sample background variation
        bg = np.zeros((h, w, 3), dtype=np.uint8)
        noise = rng.integers(-18, 19, size=(h, w, 3))
        bg[..., 0] = np.clip(base_r // 3 + 40 + noise[..., 0], 0, 255)
        bg[..., 1] = np.clip(base_g // 3 + 40 + noise[..., 1], 0, 255)
        bg[..., 2] = np.clip(base_b // 3 + 40 + noise[..., 2], 0, 255)
        im = Image.fromarray(bg, mode="RGB")
        draw = ImageDraw.Draw(im)

        cx = w // 2 + int(rng.integers(-8, 9))
        cy = h // 2 + int(rng.integers(-8, 9))
        rad = min(w, h) // 4 + int(rng.integers(-3, 4))
        fg = (
            int(np.clip(base_r + rng.integers(-25, 26), 0, 255)),
            int(np.clip(base_g + rng.integers(-25, 26), 0, 255)),
            int(np.clip(base_b + rng.integers(-25, 26), 0, 255)),
        )
        accent = (255 - fg[0], 255 - fg[1], 255 - fg[2])

        shape_id = cls_idx % 5
        if shape_id == 0:
            draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=fg, outline=accent, width=2)
        elif shape_id == 1:
            draw.rectangle([cx - rad, cy - rad, cx + rad, cy + rad], fill=fg, outline=accent, width=2)
        elif shape_id == 2:
            draw.polygon([(cx, cy - rad), (cx - rad, cy + rad), (cx + rad, cy + rad)], fill=fg, outline=accent)
        elif shape_id == 3:
            draw.polygon([(cx, cy - rad), (cx + rad, cy), (cx, cy + rad), (cx - rad, cy)], fill=fg, outline=accent)
        else:
            draw.rectangle([cx - rad, cy - rad // 2, cx + rad, cy + rad // 2], fill=fg)
            draw.rectangle([cx - rad // 2, cy - rad, cx + rad // 2, cy + rad], fill=fg)

        # Inject realistic ImageNet edge cases: grayscale (L) and CMYK files!
        if not is_test and sample_idx == 0:
            return im.convert("L")
        if not is_test and sample_idx == 1 and cls_idx < 3:
            return im.convert("CMYK")
        return im

    for cls_info in card["classes"]:
        cls_idx = int(cls_info["local_label"])
        wnid = cls_info["wnid"]
        c_train_dir = train_root / wnid
        c_val_dir = val_root / wnid
        c_train_dir.mkdir(parents=True, exist_ok=True)
        c_val_dir.mkdir(parents=True, exist_ok=True)

        # Slight realistic class count variation (like ImageNet classes having 1150..1300)
        n_tv = trainval_per_class - (cls_idx % 3) * 5
        for i in range(n_tv):
            im = make_class_image(cls_idx, i, is_test=False)
            out_path = c_train_dir / f"{wnid}_{i:04d}.JPEG"
            if im.mode == "CMYK":
                im.save(out_path, format="JPEG")
            else:
                im.save(out_path, format="JPEG", quality=92)

        # Inject 1 intentionally corrupt file in class 0 to verify rejection logging!
        if cls_idx == 0:
            (c_train_dir / f"{wnid}_corrupt.JPEG").write_bytes(b"NOT_A_VALID_JPEG_FILE")

        for i in range(test_per_class):
            im = make_class_image(cls_idx, i, is_test=True)
            im.save(c_val_dir / f"ILSVRC2012_val_{cls_idx:02d}_{i:04d}.JPEG", format="JPEG", quality=92)

    return temp_raw_root


def plot_fig1_class_examples(
    X_train: np.ndarray,
    y_train: np.ndarray,
    class_names: list[str],
    out_path: Path,
    n_per_class: int = 5,
    seed: int = 42,
) -> None:
    """Generate Figure 1: example 64x64 RGB images for every class after preprocessing."""
    rng = np.random.default_rng(seed)
    n_classes = len(class_names)
    fig, axes = plt.subplots(n_classes, n_per_class, figsize=(n_per_class * 1.8, n_classes * 1.55))
    for c in range(n_classes):
        idxs = np.where(y_train == c)[0]
        chosen = rng.choice(idxs, size=min(n_per_class, len(idxs)), replace=False)
        for j in range(n_per_class):
            ax = axes[c, j]
            ax.imshow(X_train[chosen[j]])
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(f"{c}: {class_names[c]}", rotation=0, labelpad=65, va="center", fontsize=9, fontweight="bold")
    fig.suptitle("Figure 1: Example 64x64 RGB Images of All 10 Classes After Preprocessing", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0.08, 0.0, 1.0, 0.97])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def build_dataset(
    card_path: Path,
    source_mode: str,
    raw_root: Path | None,
    output_npz: Path,
    splits_dir: Path,
    table_csv: Path,
    fig1_path: Path,
    synthetic_per_class: int = 120,
) -> dict[str, Any]:
    card = load_assignment_card(card_path)
    seed = int(card.get("seed", 42))
    img_size = int(card.get("image_size", 64))
    val_frac = float(card.get("val_fraction", 0.10))
    frac_10pct = float(card.get("label_efficiency_fraction", 0.10))
    class_names = [c["name"] for c in card["classes"]]
    wnids = [c["wnid"] for c in card["classes"]]

    if source_mode == "synthetic":
        synth_dir = PROJECT_ROOT / "data" / "raw_synthetic_smoke"
        raw_root = create_synthetic_raw_dataset(
            synth_dir, card, trainval_per_class=synthetic_per_class, test_per_class=50, seed=seed
        )
        fs_mode = "local"
    else:
        assert raw_root is not None, "--raw-root is required for kaggle/local mode."
        fs_mode = source_mode

    trainval_items, test_items = collect_from_filesystem(raw_root, card, source_mode=fs_mode)

    # Process all trainval images deterministically
    excluded_files = set(card.get("excluded_files", []))
    tv_images: list[np.ndarray] = []
    tv_labels: list[int] = []
    tv_ids: list[str] = []
    per_class_converted: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    per_class_rejected: dict[int, list[dict[str, str]]] = defaultdict(list)

    for img_path, lbl, rel_id in trainval_items:
        if rel_id in excluded_files or img_path.name in excluded_files:
            per_class_rejected[lbl].append({"file": rel_id, "mode": "EXCLUDED", "reason": "manual_exclusion_in_card"})
            continue
        arr, orig_mode, reject_reason = process_image_file(img_path, target_size=img_size)
        if reject_reason is not None or arr is None:
            per_class_rejected[lbl].append({"file": rel_id, "mode": orig_mode, "reason": str(reject_reason)})
            continue
        if orig_mode != "RGB":
            per_class_converted[lbl][orig_mode] += 1
        tv_images.append(arr)
        tv_labels.append(lbl)
        tv_ids.append(rel_id)

    # Process all official TEST (ILSVRC-2012 val) images deterministically
    test_images: list[np.ndarray] = []
    test_labels: list[int] = []
    test_ids: list[str] = []

    for img_path, lbl, rel_id in test_items:
        if rel_id in excluded_files or img_path.name in excluded_files:
            per_class_rejected[lbl].append({"file": rel_id, "mode": "EXCLUDED", "reason": "manual_exclusion_in_card"})
            continue
        arr, orig_mode, reject_reason = process_image_file(img_path, target_size=img_size)
        if reject_reason is not None or arr is None:
            per_class_rejected[lbl].append({"file": rel_id, "mode": orig_mode, "reason": str(reject_reason)})
            continue
        if orig_mode != "RGB":
            per_class_converted[lbl][orig_mode] += 1
        test_images.append(arr)
        test_labels.append(lbl)
        test_ids.append(rel_id)

    X_tv = np.stack(tv_images, axis=0)
    y_tv = np.asarray(tv_labels, dtype=np.int64)
    X_test = np.stack(test_images, axis=0)
    y_test = np.asarray(test_labels, dtype=np.int64)

    # Stratified TRAIN (90%) / VAL (10%) split
    sss_val = StratifiedShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    train_idx_raw, val_idx_raw = next(sss_val.split(np.zeros(len(y_tv)), y_tv))
    train_idx_raw = np.sort(train_idx_raw)
    val_idx_raw = np.sort(val_idx_raw)

    X_train, y_train = X_tv[train_idx_raw], y_tv[train_idx_raw]
    X_val, y_val = X_tv[val_idx_raw], y_tv[val_idx_raw]

    # Fixed-seed 10% class-stratified subset of TRAIN (reused in M1 Step 4 & M2 Section 5)
    sss_10 = StratifiedShuffleSplit(n_splits=1, train_size=frac_10pct, random_state=seed)
    train_10pct_idx, _ = next(sss_10.split(np.zeros(len(y_train)), y_train))
    train_10pct_idx = np.sort(train_10pct_idx)

    # Save single compact archive for fast RAM loading (Colab & Local RTX 3060)
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_npz,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        train_10pct_idx=train_10pct_idx,
        class_names=np.array(class_names),
        wnids=np.array(wnids),
    )

    # Save reproducible split index files in data/splits/
    splits_dir.mkdir(parents=True, exist_ok=True)
    (splits_dir / "train_idx.json").write_text(
        json.dumps({"seed": seed, "count": len(train_idx_raw), "files": [tv_ids[i] for i in train_idx_raw]}, indent=2),
        encoding="utf-8",
    )
    (splits_dir / "val_idx.json").write_text(
        json.dumps({"seed": seed, "count": len(val_idx_raw), "files": [tv_ids[i] for i in val_idx_raw]}, indent=2),
        encoding="utf-8",
    )
    (splits_dir / "test_idx.json").write_text(
        json.dumps({"seed": seed, "count": len(test_ids), "files": test_ids}, indent=2),
        encoding="utf-8",
    )
    (splits_dir / "train_10pct_idx.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "fraction": frac_10pct,
                "count": len(train_10pct_idx),
                "indices_into_X_train": train_10pct_idx.tolist(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Compute Class Balance report & Table 1.1 CSV
    table_csv.parent.mkdir(parents=True, exist_ok=True)
    table_rows: list[dict[str, Any]] = []
    train_counts_per_class = []
    for cls_info in card["classes"]:
        c = int(cls_info["local_label"])
        n_tr = int((y_train == c).sum())
        n_tr10 = int((y_train[train_10pct_idx] == c).sum())
        n_va = int((y_val == c).sum())
        n_te = int((y_test == c).sum())
        train_counts_per_class.append(n_tr)

        conv_str = ", ".join(f"{m}->{cnt}" for m, cnt in sorted(per_class_converted[c].items())) or "None"
        rej_list = per_class_rejected[c]
        rej_str = (
            f"{len(rej_list)} ({'; '.join(r['reason'] for r in rej_list[:3])})" if rej_list else "0"
        )
        table_rows.append(
            {
                "local_label": c,
                "wnid": cls_info["wnid"],
                "class_name": cls_info["name"],
                "train_count": n_tr,
                "train_10pct_count": n_tr10,
                "val_count": n_va,
                "test_count": n_te,
                "converted_to_rgb": conv_str,
                "rejected_files": rej_str,
            }
        )

    # Add TOTAL summary row
    total_converted = sum(sum(d.values()) for d in per_class_converted.values())
    total_rejected = sum(len(v) for v in per_class_rejected.values())
    table_rows.append(
        {
            "local_label": "TOTAL",
            "wnid": "-",
            "class_name": "All 10 Classes",
            "train_count": int(len(y_train)),
            "train_10pct_count": int(len(train_10pct_idx)),
            "val_count": int(len(y_val)),
            "test_count": int(len(y_test)),
            "converted_to_rgb": f"total={total_converted}",
            "rejected_files": f"total={total_rejected}",
        }
    )

    fieldnames = list(table_rows[0].keys())
    with open(table_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(table_rows)

    # Class balance verification and exact float64 channel statistics
    min_c, max_c = min(train_counts_per_class), max(train_counts_per_class)
    balance_ratio = round(min_c / max(max_c, 1), 4)
    train_mean = (X_train.mean(axis=(0, 1, 2), dtype=np.float64) / 255.0).tolist()
    train_std = (X_train.std(axis=(0, 1, 2), dtype=np.float64) / 255.0).tolist()

    stats = {
        "source_mode": source_mode,
        "image_size": img_size,
        "resize_method": card.get("resize_method"),
        "seed": seed,
        "counts": {
            "train": int(len(y_train)),
            "train_10pct": int(len(train_10pct_idx)),
            "val": int(len(y_val)),
            "test": int(len(y_test)),
        },
        "class_balance": {
            "min_train_per_class": min_c,
            "max_train_per_class": max_c,
            "min_to_max_ratio": balance_ratio,
            "is_well_balanced": balance_ratio >= 0.85,
        },
        "train_rgb_mean": [round(v, 5) for v in train_mean],
        "train_rgb_std": [round(v, 5) for v in train_std],
        "total_converted_to_rgb": total_converted,
        "total_rejected": total_rejected,
        "npz_size_mb": round(output_npz.stat().st_size / (1024 ** 2), 2),
    }
    (splits_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    # Generate Figure 1
    plot_fig1_class_examples(X_train, y_train, class_names, fig1_path, n_per_class=5, seed=seed)
    return stats


def main():
    parser = argparse.ArgumentParser(description="Step 1: Build 10-class 64x64 RGB ImageNet dataset & splits.")
    parser.add_argument("--card", type=Path, default=PROJECT_ROOT / "configs" / "assignment_card.json")
    parser.add_argument("--source", choices=["kaggle", "local", "synthetic"], default="synthetic")
    parser.add_argument("--raw-root", type=Path, default=None)
    parser.add_argument("--output-npz", type=Path, default=PROJECT_ROOT / "data" / "imagenet10_64x64.npz")
    parser.add_argument("--splits-dir", type=Path, default=PROJECT_ROOT / "data" / "splits")
    parser.add_argument("--table-csv", type=Path, default=PROJECT_ROOT / "results" / "tables" / "table_1_1_dataset.csv")
    parser.add_argument("--fig1-path", type=Path, default=PROJECT_ROOT / "results" / "figures" / "fig1_class_examples.png")
    parser.add_argument("--synthetic-per-class", type=int, default=120)
    args = parser.parse_args()

    stats = build_dataset(
        card_path=args.card,
        source_mode=args.source,
        raw_root=args.raw_root,
        output_npz=args.output_npz,
        splits_dir=args.splits_dir,
        table_csv=args.table_csv,
        fig1_path=args.fig1_path,
        synthetic_per_class=args.synthetic_per_class,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
