"""
Shared utilities for reproducibility, GPU tracking, JSON run records,
SHA-256 checkpoint logging, and in-memory .npz dataset loading.

Follows Project Description (Fall 2026) Page 2 & Page 7 rules:
- Fixed seeds across random, numpy, torch
- Hardware name + peak GPU memory logging
- Every training run writes a JSON record to results/runs/<run_id>.json
- Resumed runs accumulate total training time into the same JSON record
- Checkpoints hashed with SHA-256 and recorded in results/checkpoints.csv
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def set_seed(seed: int = 42) -> None:
    """Fix all RNG seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_hardware_info() -> dict[str, Any]:
    """Return GPU / CPU hardware metadata for run records and Table 2.6."""
    info: dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": "CPU",
        "gpu_vram_gb": 0.0,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["gpu_vram_gb"] = round(props.total_memory / (1024 ** 3), 2)
    return info


def get_git_commit_hash(repo_dir: Path = PROJECT_ROOT) -> str:
    """Return short git commit hash or 'uncommitted' if git is not initialized."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_dir),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "uncommitted"
    except Exception:
        return "uncommitted"


def count_parameters(model: torch.nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}


def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_run_record(
    run_id: str,
    member: str,
    config: dict[str, Any],
    metrics: dict[str, Any],
    session_time_sec: float,
    peak_gpu_memory_mb: float,
    status: str = "completed",
    extra: dict[str, Any] | None = None,
    runs_dir: Path | None = None,
) -> Path:
    """
    Write or update results/runs/<run_id>.json.
    If the run was resumed from an earlier session, adds session_time_sec to
    existing training_time_sec and preserves max peak_gpu_memory_mb.
    """
    target_dir = runs_dir if runs_dir is not None else (PROJECT_ROOT / "results" / "runs")
    target_dir.mkdir(parents=True, exist_ok=True)
    record_path = target_dir / f"{run_id}.json"

    prev_time = 0.0
    prev_peak = 0.0
    sessions = 0
    if record_path.exists():
        try:
            old = json.loads(record_path.read_text(encoding="utf-8"))
            prev_time = float(old.get("training_time_sec", 0.0))
            prev_peak = float(old.get("peak_gpu_memory_mb", 0.0))
            sessions = int(old.get("sessions", 1))
        except Exception:
            pass

    hw = get_hardware_info()
    payload: dict[str, Any] = {
        "run_id": run_id,
        "member": member,
        "status": status,
        "commit_hash": get_git_commit_hash(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": config.get("seed", 42),
        "gpu": hw["gpu_name"],
        "hardware": hw,
        "sessions": sessions + 1,
        "training_time_sec": round(prev_time + float(session_time_sec), 3),
        "peak_gpu_memory_mb": round(max(prev_peak, float(peak_gpu_memory_mb)), 2),
        "config": config,
        "metrics": metrics,
    }
    if extra:
        payload.update(extra)

    record_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return record_path


TEAM_DRIVE_URL = "https://drive.google.com/drive/folders/1bIduFGOnEjwRDfdVUgmXjpDjmaidgx77"


def register_checkpoint(
    checkpoint_path: Path,
    checkpoint_id: str,
    run_id: str,
    member: str,
    milestone: str,
    model_name: str,
    val_metric_name: str,
    val_metric_value: float,
    cloud_url: str = TEAM_DRIVE_URL,
    csv_path: Path | None = None,
) -> str:
    """Compute SHA-256 hash of a checkpoint file and upsert into results/checkpoints.csv."""
    target_csv = csv_path if csv_path is not None else (PROJECT_ROOT / "results" / "checkpoints.csv")
    target_csv.parent.mkdir(parents=True, exist_ok=True)
    sha256 = compute_sha256(checkpoint_path)

    fieldnames = [
        "checkpoint_id",
        "run_id",
        "member",
        "milestone",
        "model_name",
        "sha256",
        "val_metric_name",
        "val_metric_value",
        "cloud_url",
    ]
    rows: list[dict[str, str]] = []
    if target_csv.exists():
        with open(target_csv, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = [r for r in reader if r.get("checkpoint_id") != checkpoint_id]

    rows.append(
        {
            "checkpoint_id": checkpoint_id,
            "run_id": run_id,
            "member": member,
            "milestone": milestone,
            "model_name": model_name,
            "sha256": sha256,
            "val_metric_name": val_metric_name,
            "val_metric_value": f"{val_metric_value:.6f}",
            "cloud_url": cloud_url,
        }
    )

    with open(target_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return sha256


class NPZImageDataset(Dataset):
    """
    Fast in-memory Dataset backed by a single imagenet10_64x64.npz archive.
    Images are stored as uint8 (N, 64, 64, 3) and returned as float32 tensors
    in [0, 1] of shape (3, 64, 64), optionally passed through `transform`.
    """

    def __init__(
        self,
        npz_path: str | Path,
        split: str = "train",
        subset_indices: list[int] | np.ndarray | None = None,
        transform=None,
    ):
        assert split in {"train", "val", "test"}, f"Invalid split: {split}"
        data = np.load(str(npz_path))
        images = data[f"X_{split}"]  # uint8 (N, 64, 64, 3)
        labels = data[f"y_{split}"]  # int64 (N,)

        if subset_indices is not None:
            idx = np.asarray(subset_indices, dtype=np.int64)
            images = images[idx]
            labels = labels[idx]

        self.images = images
        self.labels = labels.astype(np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        img = self.images[idx]  # (64, 64, 3) uint8
        # Convert HWC uint8 [0, 255] -> CHW float32 [0, 1]
        tensor = torch.from_numpy(img).permute(2, 0, 1).float().div_(255.0)
        if self.transform is not None:
            tensor = self.transform(tensor)
        label = int(self.labels[idx])
        return tensor, label


def compute_train_channel_stats(npz_path: str | Path) -> tuple[list[float], list[float]]:
    """Compute per-channel RGB mean and std on TRAIN split ONLY (zero leakage)."""
    data = np.load(str(npz_path))
    x_train = data["X_train"].astype(np.float32) / 255.0  # (N, 64, 64, 3)
    mean = x_train.mean(axis=(0, 1, 2)).tolist()
    std = x_train.std(axis=(0, 1, 2)).tolist()
    return mean, std
