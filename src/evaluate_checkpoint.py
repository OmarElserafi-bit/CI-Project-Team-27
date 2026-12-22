"""
Oral Assessment Reproducibility & SHA-256 Checkpoint Evaluator
(Youssef Khayrat — Project Description Page 7 Requirement, Team T27).

Satisfies:
  "Keep the weights of every model in your tables in cloud storage, list them
   with their SHA-256 hashes in results/checkpoints.csv, and provide one script
   that evaluates a listed checkpoint on VAL or TEST. In the oral assessment you
   may be asked to reproduce any number in your tables."

Usage examples:
  # Verify SHA-256 integrity of every listed checkpoint on disk:
  python -m src.evaluate_checkpoint --verify-all

  # Reproduce any table number on VAL or TEST live during the oral exam:
  python -m src.evaluate_checkpoint --checkpoint-id ckpt_ae_run3_latent256 --split val
  python -m src.evaluate_checkpoint --checkpoint-id ckpt_probe_mlp_100pct_best --split test
  python -m src.evaluate_checkpoint --checkpoint-id m1_c3_random_init_100pct_best --split test
  python -m src.evaluate_checkpoint --checkpoint-id ckpt_m1_c4_resnet18_100pct_best --split test
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from src.autoencoder import ConvAutoencoder, evaluate_ae
from src.classifiers_end2end import EncoderClassifier, load_base_encoder_from_checkpoint
from src.classifiers_probes import (
    LinearProbe,
    MLPProbe,
    evaluate_probe,
    extract_split_latents,
    load_frozen_autoencoder,
)
from src.pretrained_reference_eval import PretrainedResNet18Classifier
from src.step_trainer_harness import (
    build_fair_image_transforms,
    evaluate_image_classifier,
    load_train_channel_stats,
)
from src.utils import NPZImageDataset, PROJECT_ROOT, compute_sha256, get_device


def load_checkpoints_registry(csv_path: Path | None = None) -> list[dict[str, str]]:
    target = csv_path if csv_path is not None else (PROJECT_ROOT / "results" / "checkpoints.csv")
    if not target.exists():
        raise FileNotFoundError(f"Checkpoint registry not found at {target}")
    with open(target, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def resolve_checkpoint_file(
    row: dict[str, str],
    ckpt_dir: Path | None = None,
) -> Path:
    """Resolve the local `.pt` file corresponding to a row in `results/checkpoints.csv`."""
    c_dir = ckpt_dir if ckpt_dir is not None else (PROJECT_ROOT / "checkpoints")
    run_id = row["run_id"].strip()
    ckpt_id = row["checkpoint_id"].strip()
    expected_sha = row["sha256"].strip().lower()

    candidates = [
        c_dir / f"{run_id}.pt",
        c_dir / f"{run_id}_best.pt",
        c_dir / f"{ckpt_id}.pt",
        c_dir / f"{ckpt_id}_best.pt",
    ]
    for p in candidates:
        if p.exists() and compute_sha256(p).lower() == expected_sha:
            return p
    for p in candidates:
        if p.exists():
            return p

    # Fallback: scan directory by SHA-256 hash
    if c_dir.exists():
        for p in sorted(c_dir.glob("*.pt")):
            if compute_sha256(p).lower() == expected_sha:
                return p

    raise FileNotFoundError(
        f"Checkpoint file for checkpoint_id={ckpt_id!r} (run_id={run_id!r}) not found in {c_dir}. "
        f"Download it from {row.get('cloud_url', 'Team T27 cloud storage')}."
    )


def verify_all_checkpoints(
    csv_path: Path | None = None,
    ckpt_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Verify SHA-256 hashes of every entry in `results/checkpoints.csv`."""
    rows = load_checkpoints_registry(csv_path)
    report: list[dict[str, Any]] = []
    for row in rows:
        ckpt_path = resolve_checkpoint_file(row, ckpt_dir=ckpt_dir)
        actual_sha = compute_sha256(ckpt_path)
        matches = actual_sha.lower() == row["sha256"].strip().lower()
        report.append(
            {
                "checkpoint_id": row["checkpoint_id"],
                "run_id": row["run_id"],
                "member": row["member"],
                "file": ckpt_path.name,
                "sha256_match": matches,
                "expected_sha256": row["sha256"],
                "actual_sha256": actual_sha,
            }
        )
    return report


def evaluate_listed_checkpoint(
    identifier: str,
    split: str = "val",
    npz_path: Path | None = None,
    csv_path: Path | None = None,
    ckpt_dir: Path | None = None,
    strict_sha256: bool = True,
) -> dict[str, Any]:
    """
    Evaluate a checkpoint listed in `results/checkpoints.csv` (matched by `checkpoint_id`
    or `run_id`) on `val` or `test`, verifying its SHA-256 hash before loading weights.
    """
    if split not in {"val", "test"}:
        raise ValueError(f"Invalid split={split!r}; expected 'val' or 'test'.")

    target_npz = npz_path if npz_path is not None else (PROJECT_ROOT / "data" / "imagenet10_64x64.npz")
    c_dir = ckpt_dir if ckpt_dir is not None else (PROJECT_ROOT / "checkpoints")
    rows = load_checkpoints_registry(csv_path)

    matched = [
        r for r in rows if r["checkpoint_id"].strip() == identifier or r["run_id"].strip() == identifier
    ]
    if not matched:
        available = ", ".join(r["checkpoint_id"] for r in rows)
        raise KeyError(f"Unknown checkpoint identifier {identifier!r}. Available: {available}")

    row = matched[0]
    ckpt_path = resolve_checkpoint_file(row, ckpt_dir=c_dir)
    actual_sha = compute_sha256(ckpt_path)
    sha_ok = actual_sha.lower() == row["sha256"].strip().lower()
    if strict_sha256 and not sha_ok:
        raise ValueError(
            f"SHA-256 mismatch for {ckpt_path}: expected {row['sha256']}, got {actual_sha}"
        )

    device = get_device()
    blob = torch.load(ckpt_path, map_location=device, weights_only=False)
    run_id = row["run_id"].strip()
    model_name = row["model_name"].strip()

    # Case 1: Step 2 Autoencoder / VAE checkpoint
    if run_id.startswith("ae_") or "ConvAutoencoder" in model_name:
        cfg = blob["config"]
        ae = ConvAutoencoder(
            latent_dim=int(cfg.get("latent_dim", 64)),
            channels=tuple(cfg.get("channels", [32, 64, 128])),
            is_vae=bool(cfg.get("is_vae", False)),
        ).to(device)
        ae.load_state_dict(blob["model_state_dict"])
        ds = NPZImageDataset(target_npz, split=split, transform=None)
        loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=0)
        ae_metrics = evaluate_ae(
            ae,
            loader,
            device=device,
        )
        return {
            "checkpoint_id": row["checkpoint_id"],
            "run_id": run_id,
            "file": ckpt_path.name,
            "sha256_verified": sha_ok,
            "split": split,
            "family": "autoencoder",
            "metrics": ae_metrics,
        }

    # Case 2: Step 4A Frozen Encoder Probe checkpoint
    if run_id.startswith("probe_") or "Probe" in model_name:
        ae_ckpt = c_dir / f"{blob.get('ae_run_id', 'ae_run3_latent256')}_best.pt"
        ae_model, _ = load_frozen_autoencoder(ae_ckpt, device)
        ds = NPZImageDataset(target_npz, split=split, transform=None)
        loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=0)
        z_raw, y_split, encode_ms = extract_split_latents(ae_model, loader, device)

        if bool(blob.get("standardize_latents", True)):
            l_mean = blob["latent_mean"].cpu().float().unsqueeze(0)
            l_std = blob["latent_std"].cpu().float().unsqueeze(0).clamp(min=1e-6)
            z_eval = (z_raw - l_mean) / l_std
        else:
            z_eval = z_raw

        p_type = str(blob["probe_type"])
        lat_dim = int(blob["latent_dim"])
        n_cls = int(blob.get("num_classes", 10))
        t_cfg = blob["config"]
        if p_type == "linear":
            probe: torch.nn.Module = LinearProbe(latent_dim=lat_dim, num_classes=n_cls).to(device)
        else:
            probe = MLPProbe(
                latent_dim=lat_dim,
                hidden_dim=int(t_cfg["hidden_dim"]),
                dropout=float(t_cfg["dropout"]),
                num_classes=n_cls,
            ).to(device)
        probe.load_state_dict(blob["model_state_dict"])
        p_eval = evaluate_probe(probe, z_eval, y_split, device)
        p_eval.pop("y_pred", None)
        p_eval["end_to_end_inference_ms_per_img"] = round(encode_ms + p_eval["probe_inference_ms_per_img"], 5)
        return {
            "checkpoint_id": row["checkpoint_id"],
            "run_id": run_id,
            "file": ckpt_path.name,
            "sha256_verified": sha_ok,
            "split": split,
            "family": "frozen_probe",
            "metrics": p_eval,
        }

    # Case 3: Step 4C Pretrained ResNet-18 Reference Ceiling
    if "resnet18" in run_id.lower() or "resnet18" in model_name.lower():
        cfg = blob.get("config", {})
        model_r18 = PretrainedResNet18Classifier(
            num_classes=int(cfg.get("num_classes", 10)),
            input_size=int(cfg.get("input_size", 224)),
            dropout=float(cfg.get("dropout", 0.0)),
            pretrained=False,
        ).to(device)
        model_r18.load_state_dict(blob["model_state_dict"])
        mean, std = load_train_channel_stats(target_npz)
        _, eval_tf = build_fair_image_transforms(mean, std)
        ds = NPZImageDataset(target_npz, split=split, transform=eval_tf)
        loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=0)
        m_eval = evaluate_image_classifier(model_r18, loader, device=device)
        return {
            "checkpoint_id": row["checkpoint_id"],
            "run_id": run_id,
            "file": ckpt_path.name,
            "sha256_verified": sha_ok,
            "split": split,
            "family": "pretrained_resnet18_ceiling",
            "metrics": m_eval,
        }

    # Case 3b: Milestone 2 Scratch SmallResNet64 Classifier
    if "smallresnet64" in model_name.lower() or run_id.startswith("m2_resnet") or run_id.startswith("m2_best_classifier_resnet"):
        from src.m2_resnet import SmallResNet64

        cfg = blob.get("config", {})
        model_m2 = SmallResNet64(
            num_classes=int(cfg.get("num_classes", 10)),
            channels=tuple(int(c) for c in cfg.get("channels", [32, 64, 128, 256])),
            blocks_per_stage=tuple(int(b) for b in cfg.get("blocks_per_stage", [2, 2, 2, 2])),
            dropout=float(cfg.get("dropout", 0.0)),
        ).to(device)
        model_m2.load_state_dict(blob["model_state_dict"])
        mean, std = load_train_channel_stats(target_npz)
        _, eval_tf = build_fair_image_transforms(mean, std)
        ds = NPZImageDataset(target_npz, split=split, transform=eval_tf)
        loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=0)
        m_eval = evaluate_image_classifier(model_m2, loader, device=device)
        return {
            "checkpoint_id": row["checkpoint_id"],
            "run_id": run_id,
            "file": ckpt_path.name,
            "sha256_verified": sha_ok,
            "split": split,
            "family": "m2_small_resnet64",
            "metrics": m_eval,
        }

    # Case 3c: Milestone 2 Scratch SmallViT64 Classifier (Youssef)
    if (
        "smallvit64" in model_name.lower()
        or run_id.startswith("m2_vit")
        or run_id.startswith("m2_best_classifier_vit")
    ):
        from src.m2_vit import SmallViT64

        cfg = blob.get("config", {})
        model_vit = SmallViT64(
            img_size=int(cfg.get("img_size", 64)),
            patch_size=int(cfg.get("patch_size", 8)),
            num_classes=int(cfg.get("num_classes", 10)),
            embed_dim=int(cfg.get("embed_dim", 192)),
            depth=int(cfg.get("depth", 6)),
            num_heads=int(cfg.get("num_heads", 3)),
            mlp_ratio=float(cfg.get("mlp_ratio", 4.0)),
            dropout=float(cfg.get("dropout", 0.1)),
            attn_dropout=float(cfg.get("attn_dropout", 0.0)),
        ).to(device)
        model_vit.load_state_dict(blob["model_state_dict"])
        mean, std = load_train_channel_stats(target_npz)
        _, eval_tf = build_fair_image_transforms(mean, std)
        ds = NPZImageDataset(target_npz, split=split, transform=eval_tf)
        loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=0)
        m_eval = evaluate_image_classifier(model_vit, loader, device=device)
        return {
            "checkpoint_id": row["checkpoint_id"],
            "run_id": run_id,
            "file": ckpt_path.name,
            "sha256_verified": sha_ok,
            "split": split,
            "family": "m2_small_vit64",
            "metrics": m_eval,
        }

    # Case 3d: Milestone 2 Scratch SmallEfficientNet64 Classifier (Moaz)
    if (
        "smallefficientnet64" in model_name.lower()
        or run_id.startswith("m2_effnet")
        or run_id.startswith("m2_best_classifier_effnet")
    ):
        from src.m2_effnet import DEFAULT_STAGE_SPECS, SmallEfficientNet64

        cfg = blob.get("config", {})
        raw_specs = cfg.get("stage_specs", DEFAULT_STAGE_SPECS)
        stage_specs = tuple((int(c), int(n), int(s), int(e)) for c, n, s, e in raw_specs)
        model_eff = SmallEfficientNet64(
            num_classes=int(cfg.get("num_classes", 10)),
            stem_channels=int(cfg.get("stem_channels", 32)),
            head_channels=int(cfg.get("head_channels", 320)),
            stage_specs=stage_specs,
            dropout=float(cfg.get("dropout", 0.1)),
        ).to(device)
        model_eff.load_state_dict(blob["model_state_dict"])
        mean, std = load_train_channel_stats(target_npz)
        _, eval_tf = build_fair_image_transforms(mean, std)
        ds = NPZImageDataset(target_npz, split=split, transform=eval_tf)
        loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=0)
        m_eval = evaluate_image_classifier(model_eff, loader, device=device)
        return {
            "checkpoint_id": row["checkpoint_id"],
            "run_id": run_id,
            "file": ckpt_path.name,
            "sha256_verified": sha_ok,
            "split": split,
            "family": "m2_small_efficientnet64",
            "metrics": m_eval,
        }

    # Case 4: Step 4B End-to-End EncoderClassifier (Classifier 2 Fine-Tuned & Classifier 3 Random Init)
    cfg = blob.get("config", {})
    ae_ckpt = c_dir / "ae_run3_latent256_best.pt"
    base_enc, ae_cfg = load_base_encoder_from_checkpoint(ae_ckpt, device="cpu")
    lat_dim = int(cfg.get("latent_dim", ae_cfg.get("latent_dim", 256)))
    head_type = str(cfg.get("head_type", "mlp"))
    from_scratch = bool(cfg.get("from_scratch", "random_init" in run_id))
    clf = EncoderClassifier(
        base_encoder=base_enc,
        latent_dim=lat_dim,
        head_type=head_type,
        from_scratch=from_scratch,
    ).to(device)
    clf.load_state_dict(blob["model_state_dict"])
    mean, std = load_train_channel_stats(target_npz)
    _, eval_tf = build_fair_image_transforms(mean, std)
    ds = NPZImageDataset(target_npz, split=split, transform=eval_tf)
    loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=0)
    m_eval = evaluate_image_classifier(clf, loader, device=device)
    return {
        "checkpoint_id": row["checkpoint_id"],
        "run_id": run_id,
        "file": ckpt_path.name,
        "sha256_verified": sha_ok,
        "split": split,
        "family": "end2end_encoder_classifier",
        "metrics": m_eval,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify SHA-256 hashes and evaluate any checkpoint listed in results/checkpoints.csv on VAL or TEST."
    )
    parser.add_argument("--checkpoint-id", type=str, default=None, help="checkpoint_id or run_id from results/checkpoints.csv")
    parser.add_argument("--split", choices=["val", "test"], default="test", help="Split to evaluate (val or test)")
    parser.add_argument("--verify-all", action="store_true", help="Verify SHA-256 hashes of all listed checkpoints")
    parser.add_argument("--npz", type=Path, default=PROJECT_ROOT / "data" / "imagenet10_64x64.npz")
    parser.add_argument("--csv", type=Path, default=PROJECT_ROOT / "results" / "checkpoints.csv")
    args = parser.parse_args()

    if args.verify_all:
        rep = verify_all_checkpoints(csv_path=args.csv)
        all_ok = all(r["sha256_match"] for r in rep)
        for r in rep:
            status = "OK" if r["sha256_match"] else "MISMATCH"
            print(f"[{status}] {r['checkpoint_id']:36s} -> {r['file']} ({r['actual_sha256'][:12]}...)")
        if not all_ok:
            raise SystemExit(1)
        print(f"Verified {len(rep)}/{len(rep)} checkpoints in {args.csv.name} successfully.")
        if args.checkpoint_id is None:
            return

    if args.checkpoint_id is None:
        parser.error("Provide --checkpoint-id <id> or --verify-all.")

    res = evaluate_listed_checkpoint(
        identifier=args.checkpoint_id,
        split=args.split,
        npz_path=args.npz,
        csv_path=args.csv,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
