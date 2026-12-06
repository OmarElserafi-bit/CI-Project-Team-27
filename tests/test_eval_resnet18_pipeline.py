"""
Unit tests for Youssef Khayrat's Milestone 1 Step 4C & Shared Harness deliverables:
  - StepTrainer step-based budget enforcement (100% vs 10% dataset sizes) & failure logging
  - 3-Seed Statistical Spread Rule (`|Mean_A - Mean_B| > max(SD_A, SD_B)`, `ddof=1`)
  - PretrainedResNet18Classifier architecture, 64x64 vs 224x224 forward resize & param groups
  - SHA-256 checkpoint registry verification & tamper detection (`src/evaluate_checkpoint.py`)
  - Git contribution report file classification (`.py`/`.toml` vs `.ipynb` vs `.json`/`.csv`)
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.evaluate_checkpoint import evaluate_listed_checkpoint, verify_all_checkpoints
from src.git_contribution_report import canonicalize_member, classify_file_category
from src.pretrained_reference_eval import PretrainedResNet18Classifier
from src.step_trainer_harness import (
    StepTrainer,
    StepTrainerConfig,
    evaluate_image_classifier,
    is_real_difference_3seeds,
    train_by_steps,
)
from src.utils import count_parameters, register_checkpoint


class _TinyImageNet10CNN(nn.Module):
    def __init__(self, num_classes: int = 10, inject_nan_at_forward: bool = False):
        super().__init__()
        self.inject_nan = inject_nan_at_forward
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, stride=4, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(8, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        if self.inject_nan:
            return out * float("nan")
        return out


def test_step_trainer_enforces_exact_step_budget_across_dataset_sizes(tmp_path: Path):
    """
    Verify step-budget parity: a large dataset (120 images) and a 10% subset
    (12 images) both execute the exact same `max_steps = 10` weight updates.
    """
    x_full = torch.rand(120, 3, 64, 64)
    y_full = torch.randint(0, 10, (120,))
    x_10pct = x_full[:12]
    y_10pct = y_full[:12]
    val_loader = DataLoader(TensorDataset(x_full[:16], y_full[:16]), batch_size=8, shuffle=False)

    for tag, x_tr, y_tr in [("full", x_full, y_full), ("sub10", x_10pct, y_10pct)]:
        loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=8, shuffle=True)
        model = _TinyImageNet10CNN()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        res = train_by_steps(
            model=model,
            train_loader=loader,
            val_loader=val_loader,
            optimizer=opt,
            max_steps=10,
            eval_every_steps=5,
            patience_evals=5,
            seed=42,
            run_id=f"test_step_{tag}",
            device="cpu",
            ckpt_dir=tmp_path / "ckpts",
            runs_dir=tmp_path / "runs",
            register_ckpt=False,
        )
        assert res["metrics"]["steps_completed"] == 10
        run_json = json.loads((tmp_path / "runs" / f"test_step_{tag}.json").read_text(encoding="utf-8"))
        assert run_json["status"] == "completed"
        assert run_json["metrics"]["steps_completed"] == 10


def test_step_trainer_logs_failed_runs_to_json(tmp_path: Path):
    """Project Brief Page 7: even failed training runs must write a JSON record to results/runs/."""
    x = torch.rand(16, 3, 64, 64)
    y = torch.randint(0, 10, (16,))
    loader = DataLoader(TensorDataset(x, y), batch_size=8)

    bad_model = _TinyImageNet10CNN(inject_nan_at_forward=True)
    opt = torch.optim.SGD(bad_model.parameters(), lr=0.01)
    trainer = StepTrainer(
        trainer_cfg=StepTrainerConfig(run_id="test_nan_failure", max_steps=4, eval_every_steps=2),
        full_config_dict={"seed": 42},
        ckpt_dir=tmp_path / "ckpts",
        runs_dir=tmp_path / "runs",
        register_ckpt=False,
    )
    with pytest.raises(FloatingPointError):
        trainer.fit(bad_model, loader, loader, opt, device="cpu")

    fail_record = tmp_path / "runs" / "test_nan_failure.json"
    assert fail_record.exists()
    payload = json.loads(fail_record.read_text(encoding="utf-8"))
    assert payload["status"] == "failed"


def test_3seed_statistical_gap_rule():
    """Verify 3-seed statistical spread rule: |Mean_A - Mean_B| > max(SD_A, SD_B) with sample SD (ddof=1)."""
    # Clear gap: Mean_A=0.56, SD_A=0.01 vs Mean_B=0.52, SD_B=0.01 -> gap 0.04 > 0.01
    real, stats = is_real_difference_3seeds([0.55, 0.56, 0.57], [0.51, 0.52, 0.53])
    assert real is True
    assert stats["abs_mean_gap"] > stats["max_sd"]

    # Overlapping spread: Mean_A=0.53, SD_A=0.04 vs Mean_B=0.51, SD_B=0.01 -> gap 0.02 <= 0.04
    tie, stats_tie = is_real_difference_3seeds([0.49, 0.53, 0.57], [0.50, 0.51, 0.52])
    assert tie is False
    assert stats_tie["abs_mean_gap"] <= stats_tie["max_sd"]


def test_pretrained_resnet18_shapes_and_disjoint_param_groups():
    """Verify ResNet-18 wrapper works at both 64x64 and 224x224 without downloading weights."""
    x = torch.rand(2, 3, 64, 64)
    for in_sz in (64, 224):
        model = PretrainedResNet18Classifier(num_classes=10, input_size=in_sz, dropout=0.2, pretrained=False)
        logits = model(x)
        assert logits.shape == (2, 10)

        bb_ids = {id(p) for p in model.backbone_parameters()}
        hd_ids = {id(p) for p in model.head_parameters()}
        assert len(bb_ids.intersection(hd_ids)) == 0
        assert len(bb_ids) + len(hd_ids) == len(list(model.parameters()))
        total_p = count_parameters(model)["total"]
        assert 11_100_000 < total_p < 11_300_000

    loader = DataLoader(TensorDataset(x, torch.tensor([0, 9])), batch_size=2)
    ev = evaluate_image_classifier(model, loader, device="cpu", return_predictions=True)
    assert ev["confusion_matrix"].shape == (10, 10)
    assert ev["inference_ms_per_img"] >= 0.0


def test_checkpoint_evaluator_sha256_tamper_detection(tmp_path: Path):
    """Verify `evaluate_checkpoint.py` enforces SHA-256 integrity on registered checkpoints."""
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    csv_path = tmp_path / "checkpoints.csv"

    m = PretrainedResNet18Classifier(num_classes=10, input_size=64, pretrained=False)
    ckpt_file = ckpt_dir / "dummy_resnet18_best.pt"
    torch.save({"config": {"num_classes": 10, "input_size": 64}, "model_state_dict": m.state_dict()}, ckpt_file)

    register_checkpoint(
        checkpoint_path=ckpt_file,
        checkpoint_id="ckpt_dummy_resnet18",
        run_id="dummy_resnet18",
        member="Youssef",
        milestone="M1",
        model_name="ResNet18",
        val_metric_name="val_macro_f1",
        val_metric_value=0.5,
        csv_path=csv_path,
    )
    rep = verify_all_checkpoints(csv_path=csv_path, ckpt_dir=ckpt_dir)
    assert len(rep) == 1 and rep[0]["sha256_match"] is True

    # Corrupt file bytes -> SHA-256 check must detect mismatch
    ckpt_file.write_bytes(ckpt_file.read_bytes() + b"tampered")
    rep_bad = verify_all_checkpoints(csv_path=csv_path, ckpt_dir=ckpt_dir)
    assert rep_bad[0]["sha256_match"] is False
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        evaluate_listed_checkpoint(
            "ckpt_dummy_resnet18",
            split="val",
            csv_path=csv_path,
            ckpt_dir=ckpt_dir,
            strict_sha256=True,
        )


def test_git_contribution_classifiers_and_canonical_names():
    assert classify_file_category("src/pretrained_reference_eval.py") == "code"
    assert classify_file_category("pyproject.toml") == "code"
    assert classify_file_category("notebooks/kaggle_build_dataset.ipynb") == "notebook"
    assert classify_file_category("results/tables/table_1_3_classifiers.csv") == "other"
    assert classify_file_category("data/splits/train_10pct_idx.json") == "other"

    assert canonicalize_member("Youssef Khayrat", "yousefkhairat3-cmd@users.noreply.github.com") == "Youssef Khayrat"
    assert canonicalize_member("Omar Elserafi", "OmarElserafi-bit@users.noreply.github.com") == "Omar Elserafi"
    assert canonicalize_member("Hazem_Khairy", "hazem@users.noreply.github.com") == "Hazem Khairy"
