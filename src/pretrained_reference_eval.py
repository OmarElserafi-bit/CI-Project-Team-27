"""
Milestone 1 — Step 4C (Youssef Khayrat, Team T27):
  1. Pretrained Reference Ceiling: ImageNet-1k Pretrained ResNet-18 fine-tuned on TRAIN
     under the team's shared step budget (`max_steps = 2730`, `eval_every_steps = 91`,
     `patience = 8`, identical 64x64 augmentation & TRAIN-only channel normalization,
     <= 8 hyperparameter trials). Explicitly states input resolution (`64x64` vs `224x224`)
     and flags VAL as contaminated/optimistic (compare on TEST only as an upper ceiling).
  2. Table 1.3 Assembly (`results/tables/table_1_3_classifiers.{csv,md}`):
     All 5 classifiers at 100% labels (Linear Probe, MLP Probe, Fine-Tuned Encoder,
     Supervised Baseline, Pretrained ResNet-18 Reference).
  3. Table 1.4 Assembly (`results/tables/table_1_4_label_efficiency.{csv,md}` &
     `table_1_4_significance.json`):
     Linear Probe, Fine-Tuned Encoder, and Supervised Baseline at 10% labels (Mean +/- SD
     over 3 seeds: 42, 123, 999) next to 100% results, enforcing the 3-Seed Spread Rule
     `|Mean_A - Mean_B| > max(SD_A, SD_B)`.
  4. Figure 5 Confusion Matrices (`results/figures/fig5_*.png`):
     TEST 10x10 Confusion Matrix of the best classifier chosen strictly by VAL Macro-F1
     (excluding Pretrained Reference), visual examples of the most-confused class pair,
     and side-by-side TEST confusion matrices of all 5 classifiers.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights, resnet18

from src.classifiers_end2end import EncoderClassifier, load_base_encoder_from_checkpoint
from src.classifiers_probes import (
    LinearProbe,
    MLPProbe,
    extract_split_latents,
    load_frozen_autoencoder,
)
from src.step_trainer_harness import (
    SHARED_BATCH_SIZE,
    SHARED_EVAL_EVERY_STEPS,
    SHARED_MAX_STEPS,
    SHARED_PATIENCE_EVALS,
    StepTrainer,
    StepTrainerConfig,
    build_fair_image_transforms,
    evaluate_image_classifier,
    is_real_difference_3seeds,
    load_train_channel_stats,
)
from src.utils import (
    NPZImageDataset,
    PROJECT_ROOT,
    count_parameters,
    get_device,
    register_checkpoint,
    save_run_record,
    set_seed,
)


class PretrainedResNet18Classifier(nn.Module):
    """
    ImageNet-1k pretrained ResNet-18 adapted to Team T27's 10 classes.

    Input protocol (Project Brief Page 3: "state the input size you feed it"):
      - Receives 64x64 images after the exact same 64x64 data augmentation and
        TRAIN-only RGB normalization used for Classifiers 2 & 3.
      - If `input_size != 64` (e.g. `input_size = 224`), bilinearly resizes tensors
        to `(input_size, input_size)` inside `forward()` prior to `conv1` so the
        pretrained 7x7 stem and 4 residual stages operate at native spatial scale.
    """

    def __init__(
        self,
        num_classes: int = 10,
        input_size: int = 224,
        dropout: float = 0.0,
        pretrained: bool = True,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.input_size = int(input_size)
        self.dropout = float(dropout)
        self.pretrained = bool(pretrained)

        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = resnet18(weights=weights)
        in_features = int(self.backbone.fc.in_features)

        # Replace 1000-class head with fresh randomly-initialised 10-class head
        if self.dropout > 0.0:
            head: nn.Module = nn.Sequential(
                nn.Dropout(p=self.dropout),
                nn.Linear(in_features, self.num_classes),
            )
            nn.init.kaiming_normal_(head[1].weight, nonlinearity="linear")
            nn.init.zeros_(head[1].bias)
        else:
            head = nn.Linear(in_features, self.num_classes)
            nn.init.kaiming_normal_(head.weight, nonlinearity="linear")
            nn.init.zeros_(head.bias)
        self.backbone.fc = head

    def backbone_parameters(self) -> list[nn.Parameter]:
        return [p for name, p in self.backbone.named_parameters() if not name.startswith("fc.")]

    def head_parameters(self) -> list[nn.Parameter]:
        return list(self.backbone.fc.parameters())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.input_size or x.shape[-2] != self.input_size:
            x = F.interpolate(
                x,
                size=(self.input_size, self.input_size),
                mode="bilinear",
                align_corners=False,
            )
        return self.backbone(x)


def load_class_names(card_path: Path | None = None) -> list[str]:
    target = card_path if card_path is not None else (PROJECT_ROOT / "configs" / "assignment_card.json")
    card = json.loads(target.read_text(encoding="utf-8"))
    classes = sorted(card["classes"], key=lambda c: int(c["local_label"]))
    return [str(c["name"]) for c in classes]


def run_resnet18_ceiling_study(
    config_path: Path | None = None,
    npz_path: Path | None = None,
    ckpt_dir: Path | None = None,
    runs_dir: Path | None = None,
    tables_dir: Path | None = None,
    checkpoints_csv: Path | None = None,
    pretrained: bool = True,
) -> dict[str, Any]:
    """
    Execute <= 8 hyperparameter trials for the ImageNet-1k Pretrained ResNet-18 Ceiling
    at 100% of TRAIN labels, select the winning trial on VAL Macro-F1, and evaluate
    that winner ONCE on TEST.
    """
    cfg_file = config_path if config_path is not None else (PROJECT_ROOT / "configs" / "resnet18_m1.json")
    study_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))

    member = str(study_cfg.get("member", "Youssef"))
    milestone = str(study_cfg.get("milestone", "M1"))
    num_classes = int(study_cfg.get("num_classes", 10))
    seed = int(study_cfg.get("seed", 42))
    batch_size = int(study_cfg.get("batch_size", SHARED_BATCH_SIZE))
    max_steps = int(study_cfg.get("max_steps", SHARED_MAX_STEPS))
    eval_every = int(study_cfg.get("eval_every_steps", SHARED_EVAL_EVERY_STEPS))
    patience = int(study_cfg.get("patience_evals", SHARED_PATIENCE_EVALS))
    trials = list(study_cfg["trials"])
    if len(trials) > 8:
        raise ValueError(f"ResNet-18 study has {len(trials)} trials; course rule allows at most 8!")

    target_npz = npz_path if npz_path is not None else (PROJECT_ROOT / study_cfg.get("npz_path", "data/imagenet10_64x64.npz"))
    target_ckpt_dir = ckpt_dir if ckpt_dir is not None else (PROJECT_ROOT / "checkpoints")
    trials_tmp_dir = target_ckpt_dir / "trials_tmp"
    trials_tmp_dir.mkdir(parents=True, exist_ok=True)
    target_runs_dir = runs_dir if runs_dir is not None else (PROJECT_ROOT / "results" / "runs")
    target_tables_dir = tables_dir if tables_dir is not None else (PROJECT_ROOT / "results" / "tables")
    target_tables_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    mean, std = load_train_channel_stats(target_npz)
    train_tf, eval_tf = build_fair_image_transforms(mean, std)

    train_ds = NPZImageDataset(target_npz, split="train", transform=train_tf)
    val_ds = NPZImageDataset(target_npz, split="val", transform=eval_tf)
    test_ds = NPZImageDataset(target_npz, split="test", transform=eval_tf)

    pin = device.type == "cuda"
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin)

    trial_results: list[dict[str, Any]] = []
    for t in trials:
        tid = int(t["trial_id"])
        input_size = int(t["input_size"])
        lr_backbone = float(t["lr_backbone"])
        lr_head = float(t["lr_head"])
        weight_decay = float(t["weight_decay"])
        dropout = float(t.get("dropout", 0.0))

        run_id = f"m1_c4_resnet18_100pct_t{tid}"
        set_seed(seed)
        gen = torch.Generator()
        gen.manual_seed(seed)
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            drop_last=False,
            pin_memory=pin,
            generator=gen,
        )

        model = PretrainedResNet18Classifier(
            num_classes=num_classes,
            input_size=input_size,
            dropout=dropout,
            pretrained=pretrained,
        )
        optimizer = torch.optim.AdamW(
            [
                {"params": model.backbone_parameters(), "lr": lr_backbone},
                {"params": model.head_parameters(), "lr": lr_head},
            ],
            weight_decay=weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(max_steps, 1))

        trial_cfg_record = {
            "run_id": run_id,
            "model_name": f"ResNet18_ImageNet1k_Ceiling(input={input_size}x{input_size})",
            "classifier_tag": "c4_resnet18_pretrained",
            "pretrained_weights": "IMAGENET1K_V1" if pretrained else "NONE",
            "val_contaminated_by_pretraining": bool(pretrained),
            "compare_on_split": "TEST_ONLY",
            "label_fraction": 1.0,
            "trial_id": tid,
            "input_size": input_size,
            "lr_backbone": lr_backbone,
            "lr_head": lr_head,
            "weight_decay": weight_decay,
            "dropout": dropout,
            "batch_size": batch_size,
            "max_steps": max_steps,
            "eval_every_steps": eval_every,
            "patience": patience,
            "seed": seed,
        }

        trainer = StepTrainer(
            trainer_cfg=StepTrainerConfig(
                run_id=run_id,
                member=member,
                milestone=milestone,
                model_name=trial_cfg_record["model_name"],
                seed=seed,
                max_steps=max_steps,
                eval_every_steps=eval_every,
                patience_evals=patience,
            ),
            full_config_dict=trial_cfg_record,
            ckpt_dir=trials_tmp_dir,
            runs_dir=target_runs_dir,
            checkpoints_csv=checkpoints_csv,
            register_ckpt=False,
        )
        res = trainer.fit(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            test_loader=None,  # Zero TEST leakage during hyperparameter trial sweep!
            device=device,
        )
        trial_results.append({"trial_id": tid, "config": trial_cfg_record, **res})

    # Select winning trial on VAL Macro-F1 (used strictly to pick among ResNet-18 trials)
    winner = max(trial_results, key=lambda r: float(r["metrics"]["val_macro_f1"]))
    win_cfg = dict(winner["config"])
    win_model = PretrainedResNet18Classifier(
        num_classes=num_classes,
        input_size=int(win_cfg["input_size"]),
        dropout=float(win_cfg["dropout"]),
        pretrained=False,  # State dict already contains fine-tuned weights
    ).to(device)
    win_ckpt_blob = torch.load(winner["checkpoint_path"], map_location=device, weights_only=False)
    win_model.load_state_dict(win_ckpt_blob["model_state_dict"])

    # Evaluate the single winning ResNet-18 model ONCE on TEST
    test_eval = evaluate_image_classifier(win_model, test_loader, device=device, num_classes=num_classes)
    val_eval = evaluate_image_classifier(win_model, val_loader, device=device, num_classes=num_classes)

    win_run_id = "m1_c4_resnet18_100pct_best"
    target_ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = target_ckpt_dir / f"{win_run_id}.pt"
    win_cfg_final = dict(win_cfg)
    win_cfg_final["run_id"] = win_run_id
    win_cfg_final["selected_from_trial"] = winner["run_id"]

    torch.save(
        {
            "run_id": win_run_id,
            "selected_from_trial": winner["run_id"],
            "model_name": win_cfg["model_name"],
            "config": win_cfg_final,
            "model_state_dict": {k: v.detach().cpu() for k, v in win_model.state_dict().items()},
            "best_step": winner["metrics"]["best_step"],
            "best_val_macro_f1": val_eval["macro_f1"],
            "best_val_top1_acc": val_eval["top1_acc"],
            "test_macro_f1": test_eval["macro_f1"],
            "test_top1_acc": test_eval["top1_acc"],
            "history": winner["history"],
        },
        best_ckpt_path,
    )

    sha256 = register_checkpoint(
        checkpoint_path=best_ckpt_path,
        checkpoint_id=f"ckpt_{win_run_id}",
        run_id=win_run_id,
        member=member,
        milestone=milestone,
        model_name=win_cfg["model_name"],
        val_metric_name="val_macro_f1",
        val_metric_value=val_eval["macro_f1"],
        cloud_url=f"https://github.com/OmarElserafi-bit/CI-Project-Team-27/blob/main/checkpoints/{best_ckpt_path.name}",
        csv_path=checkpoints_csv,
    )

    win_metrics = {
        "best_step": int(winner["metrics"]["best_step"]),
        "steps_completed": int(winner["metrics"]["steps_completed"]),
        "val_top1_acc": val_eval["top1_acc"],
        "val_macro_f1": val_eval["macro_f1"],
        "val_loss": val_eval["loss"],
        "val_optimistic_contaminated": True,
        "test_top1_acc": test_eval["top1_acc"],
        "test_macro_f1": test_eval["macro_f1"],
        "test_loss": test_eval["loss"],
        "inference_ms_per_img": test_eval["inference_ms_per_img"],
        "params": count_parameters(win_model),
    }

    # Remove existing best json before writing so resumed accumulation doesn't double-count
    best_json_path = target_runs_dir / f"{win_run_id}.json"
    if best_json_path.exists():
        best_json_path.unlink()

    save_run_record(
        run_id=win_run_id,
        member=member,
        config=win_cfg_final,
        metrics=win_metrics,
        session_time_sec=float(winner["training_time_sec"]),
        peak_gpu_memory_mb=float(winner["peak_gpu_memory_mb"]),
        status="completed",
        extra={
            "winning_trial": int(winner["trial_id"]),
            "selected_from_trial": winner["run_id"],
            "checkpoint": f"checkpoints/{best_ckpt_path.name}",
            "checkpoint_sha256": sha256,
            "history": winner["history"],
        },
        runs_dir=target_runs_dir,
    )

    # Write all trials CSV (every trial reported, per Project Brief Page 4)
    trials_csv_path = target_tables_dir / "m1_c4_100pct_trials.csv"
    fieldnames = [
        "trial_id",
        "run_id",
        "input_size",
        "lr_backbone",
        "lr_head",
        "weight_decay",
        "dropout",
        "best_step",
        "val_top1_acc",
        "val_macro_f1",
        "test_top1_acc",
        "test_macro_f1",
        "training_time_sec",
        "peak_gpu_memory_mb",
        "chosen",
    ]
    with open(trials_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in trial_results:
            is_win = int(r["trial_id"]) == int(winner["trial_id"])
            writer.writerow(
                {
                    "trial_id": r["trial_id"],
                    "run_id": r["run_id"],
                    "input_size": r["config"]["input_size"],
                    "lr_backbone": r["config"]["lr_backbone"],
                    "lr_head": r["config"]["lr_head"],
                    "weight_decay": r["config"]["weight_decay"],
                    "dropout": r["config"]["dropout"],
                    "best_step": r["metrics"]["best_step"],
                    "val_top1_acc": r["metrics"]["val_top1_acc"],
                    "val_macro_f1": r["metrics"]["val_macro_f1"],
                    "test_top1_acc": test_eval["top1_acc"] if is_win else "",
                    "test_macro_f1": test_eval["macro_f1"] if is_win else "",
                    "training_time_sec": r["training_time_sec"],
                    "peak_gpu_memory_mb": r["peak_gpu_memory_mb"],
                    "chosen": "YES" if is_win else "",
                }
            )

    # Clean up temporary non-winning trial weights so checkpoints/ stays lightweight
    for p in trials_tmp_dir.glob("*.pt"):
        p.unlink(missing_ok=True)
    try:
        trials_tmp_dir.rmdir()
    except OSError:
        pass

    return {
        "winner_run_id": win_run_id,
        "winning_trial_id": int(winner["trial_id"]),
        "winning_config": win_cfg_final,
        "metrics": win_metrics,
        "training_time_sec": float(winner["training_time_sec"]),
        "peak_gpu_memory_mb": float(winner["peak_gpu_memory_mb"]),
        "checkpoint_path": best_ckpt_path,
        "checkpoint_sha256": sha256,
        "trials_csv": trials_csv_path,
    }


def _evaluate_all_five_winners_on_test(
    npz_path: Path,
    ckpt_dir: Path,
    device: torch.device,
) -> dict[str, dict[str, Any]]:
    """
    Evaluate all 5 winning Milestone 1 100%-label checkpoints on TEST (500 images)
    on the current hardware to obtain exact predictions, confusion matrices, and
    uniform per-image inference latency (`inference_ms_per_img`).
    """
    mean, std = load_train_channel_stats(npz_path)
    _, eval_tf = build_fair_image_transforms(mean, std)
    test_ds_norm = NPZImageDataset(npz_path, split="test", transform=eval_tf)
    test_ds_raw = NPZImageDataset(npz_path, split="test", transform=None)
    test_loader_norm = DataLoader(test_ds_norm, batch_size=128, shuffle=False, num_workers=0)
    test_loader_raw = DataLoader(test_ds_raw, batch_size=256, shuffle=False, num_workers=0)

    results: dict[str, dict[str, Any]] = {}

    # 1A & 1B: Frozen Encoder Probes (encode un-augmented TEST once with ae_run3_latent256)
    ae_ckpt = ckpt_dir / "ae_run3_latent256_best.pt"
    ae_model, _ = load_frozen_autoencoder(ae_ckpt, device)
    z_test_raw, y_test_t, encode_ms = extract_split_latents(ae_model, test_loader_raw, device)
    y_true_np = y_test_t.numpy()

    for key, ckpt_name, label in [
        ("c1a_linear_probe", "probe_linear_100pct_best.pt", "1A. Frozen Encoder + Linear Probe"),
        ("c1b_mlp_probe", "probe_mlp_100pct_best.pt", "1B. Frozen Encoder + MLP Probe (1-hidden)"),
    ]:
        blob = torch.load(ckpt_dir / ckpt_name, map_location=device, weights_only=False)
        p_type = str(blob["probe_type"])
        lat_dim = int(blob["latent_dim"])
        n_cls = int(blob.get("num_classes", 10))
        t_cfg = blob["config"]
        if p_type == "linear":
            probe: nn.Module = LinearProbe(latent_dim=lat_dim, num_classes=n_cls).to(device)
        else:
            probe = MLPProbe(
                latent_dim=lat_dim,
                hidden_dim=int(t_cfg["hidden_dim"]),
                dropout=float(t_cfg["dropout"]),
                num_classes=n_cls,
            ).to(device)
        probe.load_state_dict(blob["model_state_dict"])
        probe.eval()

        z_in = z_test_raw.clone()
        if bool(blob.get("standardize_latents", True)):
            l_mean = blob["latent_mean"].cpu().float().unsqueeze(0)
            l_std = blob["latent_std"].cpu().float().unsqueeze(0).clamp(min=1e-6)
            z_in = (z_in - l_mean) / l_std

        with torch.no_grad():
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
            t1 = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
            import time as _time
            start = _time.perf_counter()
            if t0 is not None and t1 is not None:
                t0.record()
            logits = probe(z_in.to(device))
            if t0 is not None and t1 is not None:
                t1.record()
                torch.cuda.synchronize(device)
                probe_ms = float(t0.elapsed_time(t1)) / max(len(y_true_np), 1)
            else:
                probe_ms = ((_time.perf_counter() - start) * 1000.0) / max(len(y_true_np), 1)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            y_pred = logits.argmax(dim=1).cpu().numpy()

        results[key] = {
            "display_name": label,
            "y_true": y_true_np,
            "y_pred": y_pred,
            "probs": probs,
            "confusion_matrix": confusion_matrix(y_true_np, y_pred, labels=list(range(10))),
            "inference_ms_per_img": round(encode_ms + probe_ms, 5),
        }

    # 2 & 3: End-to-End Classifiers (Fine-Tuned Encoder & Random-Init Supervised Baseline)
    base_enc, ae_cfg = load_base_encoder_from_checkpoint(ae_ckpt, device="cpu")
    lat_dim = int(ae_cfg.get("latent_dim", 256))
    for key, ckpt_name, from_scratch, label in [
        ("c2_finetuned", "m1_c2_finetuned_100pct_best_best.pt", False, "2. Fine-Tuned Encoder + MLP Head"),
        ("c3_supervised_baseline", "m1_c3_random_init_100pct_best_best.pt", True, "3. Supervised Baseline (Random Init)"),
    ]:
        blob = torch.load(ckpt_dir / ckpt_name, map_location=device, weights_only=False)
        head_type = str(blob.get("config", {}).get("head_type", "mlp"))
        clf = EncoderClassifier(
            base_encoder=base_enc,
            latent_dim=lat_dim,
            head_type=head_type,
            from_scratch=from_scratch,
        ).to(device)
        clf.load_state_dict(blob["model_state_dict"])
        ev = evaluate_image_classifier(clf, test_loader_norm, device=device, return_predictions=True)
        results[key] = {
            "display_name": label,
            "y_true": ev["y_true"],
            "y_pred": ev["y_pred"],
            "probs": ev["probs"],
            "confusion_matrix": ev["confusion_matrix"],
            "inference_ms_per_img": ev["inference_ms_per_img"],
        }

    # 4: Pretrained Reference Ceiling (ResNet-18)
    c4_ckpt = ckpt_dir / "m1_c4_resnet18_100pct_best.pt"
    if c4_ckpt.exists():
        blob = torch.load(c4_ckpt, map_location=device, weights_only=False)
        c4_cfg = blob.get("config", {})
        c4_in_size = int(c4_cfg.get("input_size", 224))
        c4_drop = float(c4_cfg.get("dropout", 0.0))
        c4_model = PretrainedResNet18Classifier(
            num_classes=10,
            input_size=c4_in_size,
            dropout=c4_drop,
            pretrained=False,
        ).to(device)
        c4_model.load_state_dict(blob["model_state_dict"])
        ev4 = evaluate_image_classifier(c4_model, test_loader_norm, device=device, return_predictions=True)
        results["c4_resnet18_ceiling"] = {
            "display_name": f"4. Pretrained ResNet-18 Ceiling ({c4_in_size}x{c4_in_size})",
            "y_true": ev4["y_true"],
            "y_pred": ev4["y_pred"],
            "probs": ev4["probs"],
            "confusion_matrix": ev4["confusion_matrix"],
            "inference_ms_per_img": ev4["inference_ms_per_img"],
        }
    else:
        cached_fig5 = PROJECT_ROOT / "results" / "tables" / "fig5_confusion_analysis.json"
        if cached_fig5.exists():
            cached_c4 = json.loads(cached_fig5.read_text(encoding="utf-8")).get("classifiers", {}).get("c4_resnet18_ceiling")
            if cached_c4 and "confusion_matrix" in cached_c4:
                cm4 = np.asarray(cached_c4["confusion_matrix"], dtype=np.int64)
                yt4, yp4 = [], []
                for r_i in range(cm4.shape[0]):
                    for c_j in range(cm4.shape[1]):
                        cnt = int(cm4[r_i, c_j])
                        if cnt > 0:
                            yt4.extend([r_i] * cnt)
                            yp4.extend([c_j] * cnt)
                results["c4_resnet18_ceiling"] = {
                    "display_name": cached_c4["display_name"],
                    "y_true": np.asarray(yt4, dtype=np.int64),
                    "y_pred": np.asarray(yp4, dtype=np.int64),
                    "probs": None,
                    "confusion_matrix": cm4,
                    "inference_ms_per_img": cached_c4["inference_ms_per_img"],
                }

    return results


def assemble_table_1_3(
    runs_dir: Path | None = None,
    tables_dir: Path | None = None,
    npz_path: Path | None = None,
    ckpt_dir: Path | None = None,
) -> dict[str, Any]:
    """
    Generate Table 1.3 (`results/tables/table_1_3_classifiers.{csv,md}`) directly from
    `results/runs/*.json` and live inference timing on saved winning checkpoints.
    """
    r_dir = runs_dir if runs_dir is not None else (PROJECT_ROOT / "results" / "runs")
    t_dir = tables_dir if tables_dir is not None else (PROJECT_ROOT / "results" / "tables")
    c_dir = ckpt_dir if ckpt_dir is not None else (PROJECT_ROOT / "checkpoints")
    target_npz = npz_path if npz_path is not None else (PROJECT_ROOT / "data" / "imagenet10_64x64.npz")
    t_dir.mkdir(parents=True, exist_ok=True)

    live_evals: dict[str, dict[str, Any]] = {}
    if target_npz.exists() and (c_dir / "ae_run3_latent256_best.pt").exists():
        live_evals = _evaluate_all_five_winners_on_test(target_npz, c_dir, get_device())

    def _read_json(name: str) -> dict[str, Any]:
        return json.loads((r_dir / name).read_text(encoding="utf-8"))

    lin = _read_json("probe_linear_100pct_best.json")
    mlp = _read_json("probe_mlp_100pct_best.json")
    c2_best = _read_json("m1_c2_finetuned_100pct_best.json")
    c2_win_t = _read_json(f"m1_c2_finetuned_100pct_t{c2_best.get('winning_trial', 3)}.json")
    c3_best = _read_json("m1_c3_random_init_100pct_best.json")
    c3_win_t = _read_json(f"m1_c3_random_init_100pct_t{c3_best.get('winning_trial', 3)}.json")
    c4_best = _read_json("m1_c4_resnet18_100pct_best.json")

    c4_input = int(c4_best["config"].get("input_size", 224))

    rows: list[dict[str, Any]] = [
        {
            "classifier": "1A. Frozen Encoder + Linear Probe (d=256)",
            "member": lin["member"],
            "val_top1_acc": lin["metrics"]["val_top1_acc"],
            "val_macro_f1": lin["metrics"]["val_macro_f1"],
            "test_top1_acc": lin["metrics"]["test_top1_acc"],
            "test_macro_f1": lin["metrics"]["test_macro_f1"],
            "trainable_params": lin["metrics"]["probe_parameters"],
            "total_params": lin["metrics"]["total_parameters"],
            "training_time_sec": lin["training_time_sec"],
            "inference_ms_per_img": lin["metrics"]["end_to_end_inference_ms_per_img"],
            "peak_gpu_memory_mb": lin["peak_gpu_memory_mb"],
            "gpu": lin["gpu"],
            "notes": f"Frozen ae_run3_latent256 (2,191,104 frozen + 2,570 head); {lin['config'].get('selected_from_trial', '')}",
        },
        {
            "classifier": f"1B. Frozen Encoder + 1-Hidden-Layer MLP Probe (d=256->{int(mlp['config'].get('hidden_dim', 256))}->10)",
            "member": mlp["member"],
            "val_top1_acc": mlp["metrics"]["val_top1_acc"],
            "val_macro_f1": mlp["metrics"]["val_macro_f1"],
            "test_top1_acc": mlp["metrics"]["test_top1_acc"],
            "test_macro_f1": mlp["metrics"]["test_macro_f1"],
            "trainable_params": mlp["metrics"]["probe_parameters"],
            "total_params": mlp["metrics"]["total_parameters"],
            "training_time_sec": mlp["training_time_sec"],
            "inference_ms_per_img": mlp["metrics"]["end_to_end_inference_ms_per_img"],
            "peak_gpu_memory_mb": mlp["peak_gpu_memory_mb"],
            "gpu": mlp["gpu"],
            "notes": f"Frozen ae_run3_latent256 (100% labels only); {mlp['config'].get('selected_from_trial', '')}",
        },
        {
            "classifier": "2. Fine-Tuned Encoder + MLP Head (End-to-End)",
            "member": c2_best["member"],
            "val_top1_acc": c2_best["metrics"]["val_top1_acc"],
            "val_macro_f1": c2_best["metrics"]["val_macro_f1"],
            "test_top1_acc": c2_best["metrics"]["test_top1_acc"],
            "test_macro_f1": c2_best["metrics"]["test_macro_f1"],
            "trainable_params": c2_best["metrics"]["params"]["trainable"],
            "total_params": c2_best["metrics"]["params"]["total"],
            "training_time_sec": c2_win_t["training_time_sec"],
            "inference_ms_per_img": live_evals.get("c2_finetuned", {}).get("inference_ms_per_img", 0.065),
            "peak_gpu_memory_mb": c2_win_t["peak_gpu_memory_mb"],
            "gpu": c2_win_t["gpu"],
            "notes": f"Init from ae_run3_latent256 + fresh random MLP head (trial {c2_best.get('winning_trial', 3)})",
        },
        {
            "classifier": "3. Supervised Baseline (Same Encoder + MLP Head, Random Init)",
            "member": c3_best["member"],
            "val_top1_acc": c3_best["metrics"]["val_top1_acc"],
            "val_macro_f1": c3_best["metrics"]["val_macro_f1"],
            "test_top1_acc": c3_best["metrics"]["test_top1_acc"],
            "test_macro_f1": c3_best["metrics"]["test_macro_f1"],
            "trainable_params": c3_best["metrics"]["params"]["trainable"],
            "total_params": c3_best["metrics"]["params"]["total"],
            "training_time_sec": c3_win_t["training_time_sec"],
            "inference_ms_per_img": live_evals.get("c3_supervised_baseline", {}).get("inference_ms_per_img", 0.065),
            "peak_gpu_memory_mb": c3_win_t["peak_gpu_memory_mb"],
            "gpu": c3_win_t["gpu"],
            "notes": f"Same arch from random weights (trial {c3_best.get('winning_trial', 3)})",
        },
        {
            "classifier": f"4. Pretrained Reference Ceiling: ImageNet-1k ResNet-18 (input {c4_input}x{c4_input})",
            "member": c4_best["member"],
            "val_top1_acc": c4_best["metrics"]["val_top1_acc"],
            "val_macro_f1": c4_best["metrics"]["val_macro_f1"],
            "test_top1_acc": c4_best["metrics"]["test_top1_acc"],
            "test_macro_f1": c4_best["metrics"]["test_macro_f1"],
            "trainable_params": c4_best["metrics"]["params"]["trainable"],
            "total_params": c4_best["metrics"]["params"]["total"],
            "training_time_sec": c4_best["training_time_sec"],
            "inference_ms_per_img": c4_best["metrics"]["inference_ms_per_img"],
            "peak_gpu_memory_mb": c4_best["peak_gpu_memory_mb"],
            "gpu": c4_best["gpu"],
            "notes": "UPPER CEILING ONLY — VAL optimistic (seen in ImageNet-1k pretraining); compare on TEST only!",
        },
    ]

    # Mark best non-pretrained classifier strictly by VAL Macro-F1
    non_pretrained = rows[:4]
    best_non_pre = max(non_pretrained, key=lambda r: float(r["val_macro_f1"]))
    for r in rows:
        r["best_non_pretrained_val"] = "YES (Fig 5)" if r is best_non_pre else ""

    csv_path = t_dir / "table_1_3_classifiers.csv"
    fields = list(rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # Markdown table for report & README
    md_lines = [
        "| Classifier (100% TRAIN Labels) | VAL Top-1 Acc | VAL Macro-F1 | TEST Top-1 Acc | TEST Macro-F1 | Trainable / Total Params | Train Time (s) | Inference (ms/img) | Peak GPU Mem (MB) | GPU | Best Non-Pretrained |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for i, r in enumerate(rows):
        is_ceiling = i == 4
        val_acc_str = f"{r['val_top1_acc']*100:.2f}%*" if is_ceiling else f"{r['val_top1_acc']*100:.2f}%"
        val_f1_str = f"{r['val_macro_f1']:.4f}*" if is_ceiling else f"{r['val_macro_f1']:.4f}"
        md_lines.append(
            f"| {r['classifier']} | {val_acc_str} | {val_f1_str} | "
            f"**{r['test_top1_acc']*100:.2f}%** | **{r['test_macro_f1']:.4f}** | "
            f"{r['trainable_params']:,} / {r['total_params']:,} | {r['training_time_sec']:.2f} | "
            f"{r['inference_ms_per_img']:.4f} | {r['peak_gpu_memory_mb']:.1f} | {r['gpu']} | "
            f"{r['best_non_pretrained_val']} |"
        )
    md_lines.append("")
    md_lines.append(
        "*Note (`*`): ImageNet-1k pretrained ResNet-18 saw all ILSVRC-2012 training images (which include Team T27 `TRAIN` and `VAL`) during pretraining, so its `VAL` scores are optimistic. It is treated strictly as an upper reference ceiling and compared with Team T27 models on **`TEST` only**.*"
    )
    md_path = t_dir / "table_1_3_classifiers.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {"rows": rows, "best_non_pretrained": best_non_pre, "csv_path": csv_path, "md_path": md_path}


def assemble_table_1_4(
    runs_dir: Path | None = None,
    tables_dir: Path | None = None,
) -> dict[str, Any]:
    """
    Generate Table 1.4 (`results/tables/table_1_4_label_efficiency.{csv,md}`) and
    `table_1_4_significance.json` comparing Linear Probe, Fine-Tuned Encoder, and
    Supervised Baseline at 10% of TRAIN labels (Mean +/- SD over seeds 42, 123, 999)
    alongside their 100% results from Table 1.3, applying `|Mean_A - Mean_B| > max(SD_A, SD_B)`.
    """
    r_dir = runs_dir if runs_dir is not None else (PROJECT_ROOT / "results" / "runs")
    t_dir = tables_dir if tables_dir is not None else (PROJECT_ROOT / "results" / "tables")
    t_dir.mkdir(parents=True, exist_ok=True)

    seeds = [42, 123, 999]

    def _read_run(run_id: str) -> dict[str, Any]:
        return json.loads((r_dir / f"{run_id}.json").read_text(encoding="utf-8"))

    specs = [
        ("c1a_linear_probe", "1A. Frozen Encoder + Linear Probe", "probe_linear_100pct_best", "probe_linear_10pct_seed"),
        ("c2_finetuned", "2. Fine-Tuned Encoder + MLP Head", "m1_c2_finetuned_100pct_best", "m1_c2_finetuned_10pct_seed"),
        ("c3_supervised_baseline", "3. Supervised Baseline (Random Init)", "m1_c3_random_init_100pct_best", "m1_c3_random_init_10pct_seed"),
    ]

    rows: list[dict[str, Any]] = []
    seed_vectors: dict[str, dict[str, list[float]]] = {}

    for key, label, best_100_id, prefix_10 in specs:
        r100 = _read_run(best_100_id)["metrics"]
        s_runs = [_read_run(f"{prefix_10}{s}")["metrics"] for s in seeds]

        val_accs = [float(m["val_top1_acc"]) for m in s_runs]
        val_f1s = [float(m["val_macro_f1"]) for m in s_runs]
        test_accs = [float(m["test_top1_acc"]) for m in s_runs]
        test_f1s = [float(m["test_macro_f1"]) for m in s_runs]

        seed_vectors[key] = {
            "label": label,
            "val_top1_acc": val_accs,
            "val_macro_f1": val_f1s,
            "test_top1_acc": test_accs,
            "test_macro_f1": test_f1s,
        }

        val_acc_mean, val_acc_sd = float(np.mean(val_accs)), float(np.std(val_accs, ddof=1))
        val_f1_mean, val_f1_sd = float(np.mean(val_f1s)), float(np.std(val_f1s, ddof=1))
        test_acc_mean, test_acc_sd = float(np.mean(test_accs)), float(np.std(test_accs, ddof=1))
        test_f1_mean, test_f1_sd = float(np.mean(test_f1s)), float(np.std(test_f1s, ddof=1))

        rows.append(
            {
                "classifier": label,
                "val_acc_100pct": round(float(r100["val_top1_acc"]), 6),
                "val_f1_100pct": round(float(r100["val_macro_f1"]), 6),
                "test_acc_100pct": round(float(r100["test_top1_acc"]), 6),
                "test_f1_100pct": round(float(r100["test_macro_f1"]), 6),
                "val_acc_10pct_mean": round(val_acc_mean, 6),
                "val_acc_10pct_sd": round(val_acc_sd, 6),
                "val_f1_10pct_mean": round(val_f1_mean, 6),
                "val_f1_10pct_sd": round(val_f1_sd, 6),
                "test_acc_10pct_mean": round(test_acc_mean, 6),
                "test_acc_10pct_sd": round(test_acc_sd, 6),
                "test_f1_10pct_mean": round(test_f1_mean, 6),
                "test_f1_10pct_sd": round(test_f1_sd, 6),
                "test_f1_drop_100_to_10": round(float(r100["test_macro_f1"]) - test_f1_mean, 6),
            }
        )

    csv_path = t_dir / "table_1_4_label_efficiency.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Pairwise 3-seed significance rule checks
    pairs = [
        ("c2_finetuned", "c1a_linear_probe", "2 (Fine-Tuned) vs 1A (Linear Probe)"),
        ("c3_supervised_baseline", "c2_finetuned", "3 (Supervised Baseline) vs 2 (Fine-Tuned)"),
        ("c3_supervised_baseline", "c1a_linear_probe", "3 (Supervised Baseline) vs 1A (Linear Probe)"),
    ]
    significance_checks: list[dict[str, Any]] = []
    for ka, kb, title in pairs:
        entry: dict[str, Any] = {"pair": title, "model_a": ka, "model_b": kb, "metrics": {}}
        for metric_name in ("val_top1_acc", "val_macro_f1", "test_top1_acc", "test_macro_f1"):
            real_diff, stats = is_real_difference_3seeds(
                seed_vectors[ka][metric_name],
                seed_vectors[kb][metric_name],
            )
            winner_str = (
                (ka if stats["mean_a"] > stats["mean_b"] else kb)
                if real_diff
                else "STATISTICAL_TIE (gap <= max_sd)"
            )
            entry["metrics"][metric_name] = {**stats, "verdict": winner_str}
        significance_checks.append(entry)

    sig_path = t_dir / "table_1_4_significance.json"
    sig_path.write_text(
        json.dumps({"seeds": seeds, "rule": "|Mean_A - Mean_B| > max(SD_A, SD_B)", "comparisons": significance_checks}, indent=2),
        encoding="utf-8",
    )

    md_lines = [
        "| Classifier | 100% VAL Acc | 100% VAL Macro-F1 | 10% VAL Acc (Mean ± SD) | 10% VAL Macro-F1 (Mean ± SD) | 100% TEST Acc | 100% TEST Macro-F1 | 10% TEST Acc (Mean ± SD) | 10% TEST Macro-F1 (Mean ± SD) | TEST Macro-F1 Drop |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['classifier']} | {r['val_acc_100pct']*100:.2f}% | {r['val_f1_100pct']:.4f} | "
            f"{r['val_acc_10pct_mean']*100:.2f}% ± {r['val_acc_10pct_sd']*100:.2f}% | "
            f"{r['val_f1_10pct_mean']:.4f} ± {r['val_f1_10pct_sd']:.4f} | "
            f"{r['test_acc_100pct']*100:.2f}% | {r['test_f1_100pct']:.4f} | "
            f"**{r['test_acc_10pct_mean']*100:.2f}% ± {r['test_acc_10pct_sd']*100:.2f}%** | "
            f"**{r['test_f1_10pct_mean']:.4f} ± {r['test_f1_10pct_sd']:.4f}** | "
            f"-{r['test_f1_drop_100_to_10']:.4f} |"
        )
    md_lines.append("")
    md_lines.append("### 3-Seed Statistical Spread Verdicts (`|Mean_A - Mean_B| > max(SD_A, SD_B)`, `ddof=1`)")
    for c in significance_checks:
        vf = c["metrics"]["val_macro_f1"]
        tf = c["metrics"]["test_macro_f1"]
        md_lines.append(
            f"- **{c['pair']}**: VAL Macro-F1 gap `{vf['abs_mean_gap']:.4f}` vs max SD `{vf['max_sd']:.4f}` -> "
            f"`{'REAL DIFFERENCE' if vf['is_real_difference'] else 'TIE'}`; "
            f"TEST Macro-F1 gap `{tf['abs_mean_gap']:.4f}` vs max SD `{tf['max_sd']:.4f}` -> "
            f"`{'REAL DIFFERENCE' if tf['is_real_difference'] else 'TIE'}`."
        )

    md_path = t_dir / "table_1_4_label_efficiency.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {
        "rows": rows,
        "significance": significance_checks,
        "csv_path": csv_path,
        "md_path": md_path,
        "significance_json": sig_path,
    }


def _find_top_confused_pairs(cm: np.ndarray, class_names: list[str], top_k: int = 3) -> list[dict[str, Any]]:
    """Rank unordered class pairs (i < j) by symmetric off-diagonal confusions CM[i, j] + CM[j, i]."""
    n = cm.shape[0]
    pairs: list[dict[str, Any]] = []
    for i in range(n):
        for j in range(i + 1, n):
            i_to_j = int(cm[i, j])
            j_to_i = int(cm[j, i])
            total = i_to_j + j_to_i
            if total > 0:
                pairs.append(
                    {
                        "class_a_idx": i,
                        "class_a_name": class_names[i],
                        "class_b_idx": j,
                        "class_b_name": class_names[j],
                        "true_a_pred_b": i_to_j,
                        "true_b_pred_a": j_to_i,
                        "total_mutual_confusions": total,
                    }
                )
    pairs.sort(key=lambda d: (d["total_mutual_confusions"], max(d["true_a_pred_b"], d["true_b_pred_a"])), reverse=True)
    return pairs[:top_k]


def generate_figure_5_confusion_matrices(
    npz_path: Path | None = None,
    ckpt_dir: Path | None = None,
    runs_dir: Path | None = None,
    figures_dir: Path | None = None,
    tables_dir: Path | None = None,
) -> dict[str, Any]:
    """
    Generate Milestone 1 Figure 5 deliverables:
      1. `fig5_confusion_matrix_best.png`: 10x10 TEST Confusion Matrix of the best
         non-pretrained classifier chosen strictly by VAL Macro-F1.
      2. `fig5_most_confused_pair_examples.png`: Real 64x64 TEST images misclassified
         between the top confused class pair(s) with softmax probabilities.
      3. `fig5_all_classifiers_confusion_matrices.png`: Side-by-side TEST confusion
         matrices across all 5 Milestone 1 classifiers.
      4. `fig5_confusion_analysis.json`: Exact counts, per-class F1, and top confused pairs.
    """
    target_npz = npz_path if npz_path is not None else (PROJECT_ROOT / "data" / "imagenet10_64x64.npz")
    c_dir = ckpt_dir if ckpt_dir is not None else (PROJECT_ROOT / "checkpoints")
    r_dir = runs_dir if runs_dir is not None else (PROJECT_ROOT / "results" / "runs")
    f_dir = figures_dir if figures_dir is not None else (PROJECT_ROOT / "results" / "figures")
    t_dir = tables_dir if tables_dir is not None else (PROJECT_ROOT / "results" / "tables")
    f_dir.mkdir(parents=True, exist_ok=True)
    t_dir.mkdir(parents=True, exist_ok=True)

    class_names = load_class_names()
    short_names = [
        f"{i}: {n.replace('soft-coated wheaten terrier', 'wheaten terrier')}"
        for i, n in enumerate(class_names)
    ]

    # Select best non-pretrained classifier strictly by VAL Macro-F1 (ZERO TEST leakage!)
    candidates = [
        ("c1a_linear_probe", "probe_linear_100pct_best.json"),
        ("c1b_mlp_probe", "probe_mlp_100pct_best.json"),
        ("c2_finetuned", "m1_c2_finetuned_100pct_best.json"),
        ("c3_supervised_baseline", "m1_c3_random_init_100pct_best.json"),
    ]
    val_scores: dict[str, float] = {}
    for key, fname in candidates:
        blob = json.loads((r_dir / fname).read_text(encoding="utf-8"))
        val_scores[key] = float(blob["metrics"]["val_macro_f1"])
    best_key = max(val_scores, key=lambda k: val_scores[k])

    evals = _evaluate_all_five_winners_on_test(target_npz, c_dir, get_device())
    best_eval = evals[best_key]
    cm_best: np.ndarray = best_eval["confusion_matrix"]
    top_pairs = _find_top_confused_pairs(cm_best, class_names, top_k=5)
    most_confused = top_pairs[0]

    # 1. Plot Figure 5A: Primary 10x10 Confusion Matrix of Best Non-Pretrained Classifier
    fig, ax = plt.subplots(figsize=(10.5, 8.8), dpi=200)
    im = ax.imshow(cm_best, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Number of TEST Images (out of 50 per class)", fontsize=10)

    y_true_b, y_pred_b = best_eval["y_true"], best_eval["y_pred"]
    acc_b = float((y_true_b == y_pred_b).mean())
    rep_b = classification_report(y_true_b, y_pred_b, labels=list(range(10)), output_dict=True, zero_division=0)
    f1_b = float(rep_b["macro avg"]["f1-score"])

    ax.set_title(
        f"Figure 5 — TEST Confusion Matrix of Best VAL Classifier\n"
        f"{best_eval['display_name']} (VAL Macro-F1 = {val_scores[best_key]:.4f} | "
        f"TEST Acc = {acc_b*100:.2f}%, TEST Macro-F1 = {f1_b:.4f})\n"
        f"Most Confused Pair: [{most_confused['class_a_idx']}: {most_confused['class_a_name']}] <-> "
        f"[{most_confused['class_b_idx']}: {most_confused['class_b_name']}] "
        f"({most_confused['total_mutual_confusions']} mutual errors: "
        f"{most_confused['true_a_pred_b']} + {most_confused['true_b_pred_a']})",
        fontsize=10.5,
        fontweight="bold",
        pad=14,
    )
    ax.set_xticks(np.arange(10))
    ax.set_yticks(np.arange(10))
    ax.set_xticklabels(short_names, rotation=38, ha="right", fontsize=9)
    ax.set_yticklabels(short_names, fontsize=9)
    ax.set_xlabel("Predicted Class Label", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Class Label", fontsize=11, fontweight="bold")

    thresh = cm_best.max() / 2.0
    ca, cb = most_confused["class_a_idx"], most_confused["class_b_idx"]
    for i in range(10):
        row_sum = max(int(cm_best[i].sum()), 1)
        for j in range(10):
            val = int(cm_best[i, j])
            pct = 100.0 * val / row_sum
            txt = f"{val}\n({pct:.0f}%)" if val > 0 else "0"
            color = "white" if val > thresh else "#1e293b"
            weight = "bold" if (i == j or (i == ca and j == cb) or (i == cb and j == ca)) else "normal"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=8, fontweight=weight)
            if (i == ca and j == cb) or (i == cb and j == ca):
                rect = plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor="#dc2626", linewidth=2.4)
                ax.add_patch(rect)

    fig.tight_layout()
    fig5_best_path = f_dir / "fig5_confusion_matrix_best.png"
    fig.savefig(fig5_best_path, dpi=200)
    plt.close(fig)

    # 2. Plot Figure 5B: Visual Examples of Misclassified TEST Images in Most-Confused Pair
    raw_npz = np.load(str(target_npz))
    x_test_uint8 = raw_npz["X_test"]  # (500, 64, 64, 3) uint8
    probs_b = best_eval["probs"]

    a_as_b_idx = np.where((y_true_b == ca) & (y_pred_b == cb))[0]
    b_as_a_idx = np.where((y_true_b == cb) & (y_pred_b == ca))[0]
    # Sort by highest wrong-class confidence
    a_as_b_idx = a_as_b_idx[np.argsort(-probs_b[a_as_b_idx, cb])] if len(a_as_b_idx) > 0 else a_as_b_idx
    b_as_a_idx = b_as_a_idx[np.argsort(-probs_b[b_as_a_idx, ca])] if len(b_as_a_idx) > 0 else b_as_a_idx

    n_cols = 4
    fig_ex, axes_ex = plt.subplots(2, n_cols, figsize=(12.0, 6.8), dpi=200)
    fig_ex.suptitle(
        f"Figure 5 (Companion) — Most-Confused TEST Class Pair Visual Examples\n"
        f"[{ca}: {class_names[ca]}] <-> [{cb}: {class_names[cb]}] "
        f"({most_confused['total_mutual_confusions']} mutual errors on TEST)",
        fontsize=11.5,
        fontweight="bold",
        y=0.97,
    )
    for row_idx, (indices, true_c, pred_c) in enumerate(
        [(a_as_b_idx, ca, cb), (b_as_a_idx, cb, ca)]
    ):
        for col_idx in range(n_cols):
            ax_c = axes_ex[row_idx, col_idx]
            ax_c.axis("off")
            if col_idx < len(indices):
                img_i = int(indices[col_idx])
                ax_c.imshow(x_test_uint8[img_i])
                conf = float(probs_b[img_i, pred_c]) * 100.0
                true_conf = float(probs_b[img_i, true_c]) * 100.0
                ax_c.set_title(
                    f"TEST #{img_i}\nTrue: {class_names[true_c]} ({true_conf:.0f}%)\n"
                    f"Pred: {class_names[pred_c]} ({conf:.0f}%)",
                    fontsize=8.5,
                    pad=6,
                )
            else:
                ax_c.text(0.5, 0.5, "No further errors\nin this direction", ha="center", va="center", fontsize=8.5)
    fig_ex.subplots_adjust(top=0.84, bottom=0.03, left=0.03, right=0.97, hspace=0.42, wspace=0.18)
    fig5_pair_path = f_dir / "fig5_most_confused_pair_examples.png"
    fig_ex.savefig(fig5_pair_path, dpi=200)
    plt.close(fig_ex)

    # 3. Plot Figure 5C: All 5 Milestone 1 Classifiers Confusion Matrices (2x3 Grid)
    ordered_keys = [
        "c1a_linear_probe",
        "c1b_mlp_probe",
        "c2_finetuned",
        "c3_supervised_baseline",
        "c4_resnet18_ceiling",
    ]
    present_keys = [k for k in ordered_keys if k in evals]
    fig_all, axes_all = plt.subplots(2, 3, figsize=(17, 11), dpi=180)
    axes_flat = axes_all.flatten()

    all_summaries: dict[str, Any] = {}
    for idx_k, k in enumerate(present_keys):
        ev_k = evals[k]
        cm_k = ev_k["confusion_matrix"]
        yt_k, yp_k = ev_k["y_true"], ev_k["y_pred"]
        acc_k = float((yt_k == yp_k).mean())
        rep_k = classification_report(yt_k, yp_k, labels=list(range(10)), output_dict=True, zero_division=0)
        f1_k = float(rep_k["macro avg"]["f1-score"])
        pairs_k = _find_top_confused_pairs(cm_k, class_names, top_k=3)

        all_summaries[k] = {
            "display_name": ev_k["display_name"],
            "test_top1_acc": round(acc_k, 6),
            "test_macro_f1": round(f1_k, 6),
            "inference_ms_per_img": ev_k["inference_ms_per_img"],
            "top_confused_pairs": pairs_k,
            "per_class_f1": {
                class_names[c]: round(float(rep_k[str(c)]["f1-score"]), 4) for c in range(10)
            },
            "confusion_matrix": cm_k.tolist(),
        }

        ax_k = axes_flat[idx_k]
        ax_k.imshow(cm_k, cmap="Purples" if k == "c4_resnet18_ceiling" else "Blues", vmin=0, vmax=50)
        ax_k.set_title(
            f"{ev_k['display_name']}\nTEST Acc: {acc_k*100:.1f}% | Macro-F1: {f1_k:.4f}",
            fontsize=9.5,
            fontweight="bold",
        )
        ax_k.set_xticks(np.arange(10))
        ax_k.set_yticks(np.arange(10))
        ax_k.set_xticklabels([str(i) for i in range(10)], fontsize=8)
        ax_k.set_yticklabels([short_names[i][:16] for i in range(10)], fontsize=7.5)
        ax_k.set_xlabel("Predicted", fontsize=8.5)
        ax_k.set_ylabel("True", fontsize=8.5)
        for r_i in range(10):
            for c_j in range(10):
                v = int(cm_k[r_i, c_j])
                if v > 0:
                    ax_k.text(
                        c_j,
                        r_i,
                        str(v),
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="white" if v > 25 else "black",
                    )

    # Panel 6: Bar chart comparing TEST Macro-F1 across all 5 classifiers
    ax_bar = axes_flat[5]
    short_bar_map = {
        "c1a_linear_probe": "1A. Frozen Linear Probe",
        "c1b_mlp_probe": "1B. Frozen MLP Probe",
        "c2_finetuned": "2. Fine-Tuned Encoder",
        "c3_supervised_baseline": "3. Supervised Baseline",
        "c4_resnet18_ceiling": "4. ResNet-18 Ceiling",
    }
    bar_f1s = [all_summaries[k]["test_macro_f1"] for k in present_keys]
    bar_colors = ["#f59e0b", "#d97706", "#8b5cf6", "#3b82f6", "#10b981"][: len(present_keys)]
    bars = ax_bar.barh(np.arange(len(present_keys)), bar_f1s, color=bar_colors, edgecolor="#1e293b")
    ax_bar.set_yticks(np.arange(len(present_keys)))
    ax_bar.set_yticklabels([short_bar_map.get(k, evals[k]["display_name"]) for k in present_keys], fontsize=9)
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0.0, 1.05)
    ax_bar.set_xlabel("TEST Macro-F1", fontsize=9.5, fontweight="bold")
    ax_bar.set_title("TEST Macro-F1 Progression Across All 5 Models", fontsize=9.5, fontweight="bold")
    ax_bar.grid(axis="x", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, bar_f1s):
        ax_bar.text(val + 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=8.5, fontweight="bold")

    fig_all.suptitle(
        "Milestone 1 — TEST Confusion Matrices Across All 5 Classifiers (500 Official ILSVRC-2012 Validation Images)",
        fontsize=13,
        fontweight="bold",
    )
    fig_all.tight_layout(rect=[0, 0, 1, 0.95])
    fig5_all_path = f_dir / "fig5_all_classifiers_confusion_matrices.png"
    fig_all.savefig(fig5_all_path, dpi=180)
    plt.close(fig_all)

    analysis_payload = {
        "best_non_pretrained_classifier_by_val_macro_f1": best_key,
        "val_macro_f1_scores": val_scores,
        "most_confused_pair_on_test": most_confused,
        "top_5_confused_pairs_best_classifier": top_pairs,
        "classifiers": all_summaries,
    }
    analysis_json_path = t_dir / "fig5_confusion_analysis.json"
    analysis_json_path.write_text(json.dumps(analysis_payload, indent=2), encoding="utf-8")

    return {
        "best_classifier_key": best_key,
        "most_confused_pair": most_confused,
        "fig5_best_path": fig5_best_path,
        "fig5_pair_path": fig5_pair_path,
        "fig5_all_path": fig5_all_path,
        "analysis_json_path": analysis_json_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Milestone 1 Step 4C (Youssef Khayrat): Pretrained ResNet-18 Ceiling, Tables 1.3/1.4 & Figure 5"
    )
    parser.add_argument(
        "--mode",
        choices=["train_resnet18", "tables", "fig5", "all"],
        default="all",
        help="Which Stage 4C deliverables to execute.",
    )
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "resnet18_m1.json")
    parser.add_argument("--npz", type=Path, default=PROJECT_ROOT / "data" / "imagenet10_64x64.npz")
    args = parser.parse_args()

    if not args.npz.exists():
        raise FileNotFoundError(
            f"Dataset archive missing at {args.npz}. Place imagenet10_64x64.npz in data/ before running."
        )

    if args.mode in {"train_resnet18", "all"}:
        res = run_resnet18_ceiling_study(config_path=args.config, npz_path=args.npz)
        print(
            f"[ResNet-18 Ceiling] Winner: trial {res['winning_trial_id']} "
            f"(input={res['winning_config']['input_size']}x{res['winning_config']['input_size']}) | "
            f"VAL* Macro-F1={res['metrics']['val_macro_f1']:.4f} | "
            f"TEST Acc={res['metrics']['test_top1_acc']*100:.2f}%, TEST Macro-F1={res['metrics']['test_macro_f1']:.4f}"
        )

    if args.mode in {"tables", "all"}:
        t13 = assemble_table_1_3(npz_path=args.npz)
        t14 = assemble_table_1_4()
        print(f"[Tables] Wrote {t13['csv_path'].name} and {t14['csv_path'].name}")

    if args.mode in {"fig5", "all"}:
        f5 = generate_figure_5_confusion_matrices(npz_path=args.npz)
        mc = f5["most_confused_pair"]
        print(
            f"[Figure 5] Best VAL non-pretrained: {f5['best_classifier_key']} | "
            f"Most confused TEST pair: {mc['class_a_name']} <-> {mc['class_b_name']} "
            f"({mc['total_mutual_confusions']} mutual confusions)"
        )


if __name__ == "__main__":
    main()
