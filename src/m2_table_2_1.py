"""
Milestone 2 — Step 1 Table 2.1 & Combined Figure 1 Compiler (Youssef Khayrat, Team T27).

Compiles:
  1. `results/tables/table_2_1_classifiers.csv` and `results/tables/table_2_1_classifiers.md`:
     Compares the three Milestone 2 scratch classifiers (SmallResNet64, SmallEfficientNet64,
     SmallViT64) against the carried-over Milestone 1 baselines (Fine-Tuned Encoder,
     Supervised Baseline CNN, and Pretrained ResNet-18 Reference Ceiling on TEST only).
  2. `results/figures/fig_m2_1_classifiers_curves.png`:
     Combined training-loss and VAL Macro-F1 curves across the winning runs of the
     Milestone 2 scratch classifiers.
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

from src.utils import PROJECT_ROOT


M2_CLASSIFIER_SPECS = [
    {
        "run_id": "m2_resnet_100pct_best",
        "display_name": "M2-1. Residual Network (SmallResNet64, Scratch)",
        "short_label": "SmallResNet64 (Residual)",
        "color": "#1f77b4",
    },
    {
        "run_id": "m2_effnet_100pct_best",
        "display_name": "M2-2. Efficient Network (SmallEfficientNet64, Scratch)",
        "short_label": "SmallEfficientNet64 (MBConv)",
        "color": "#2ca02c",
    },
    {
        "run_id": "m2_vit_100pct_best",
        "display_name": "M2-3. Vision Transformer (SmallViT64, Scratch)",
        "short_label": "SmallViT64 (ViT)",
        "color": "#d62728",
    },
]


def _load_m1_reference_rows(table_1_3_csv: Path) -> list[dict[str, Any]]:
    """Extract M1 Fine-Tuned Encoder, Supervised Baseline, and ResNet-18 (TEST only)."""
    if not table_1_3_csv.exists():
        return []
    out: list[dict[str, Any]] = []
    with open(table_1_3_csv, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            name = row["classifier"].strip()
            if name.startswith("2. Fine-Tuned"):
                out.append(
                    {
                        "classifier": "M1 Ref. Fine-Tuned Encoder + MLP Head",
                        "member": row["member"],
                        "init_type": "M1 AE Encoder (d=256)",
                        "val_top1_acc": float(row["val_top1_acc"]),
                        "val_macro_f1": float(row["val_macro_f1"]),
                        "test_top1_acc": float(row["test_top1_acc"]),
                        "test_macro_f1": float(row["test_macro_f1"]),
                        "total_params": int(float(row["total_params"])),
                        "training_time_sec": float(row["training_time_sec"]),
                        "inference_ms_per_img": float(row["inference_ms_per_img"]),
                        "peak_gpu_memory_mb": float(row["peak_gpu_memory_mb"]),
                        "selected_for_step2": "",
                        "notes": "Carried over from Milestone 1 Table 1.3",
                    }
                )
            elif name.startswith("3. Supervised Baseline"):
                out.append(
                    {
                        "classifier": "M1 Ref. Supervised Baseline CNN (Random Init)",
                        "member": row["member"],
                        "init_type": "Random Init (M1 3-layer CNN)",
                        "val_top1_acc": float(row["val_top1_acc"]),
                        "val_macro_f1": float(row["val_macro_f1"]),
                        "test_top1_acc": float(row["test_top1_acc"]),
                        "test_macro_f1": float(row["test_macro_f1"]),
                        "total_params": int(float(row["total_params"])),
                        "training_time_sec": float(row["training_time_sec"]),
                        "inference_ms_per_img": float(row["inference_ms_per_img"]),
                        "peak_gpu_memory_mb": float(row["peak_gpu_memory_mb"]),
                        "selected_for_step2": "",
                        "notes": "Carried over from Milestone 1 Table 1.3 (best M1 non-pretrained)",
                    }
                )
            elif name.startswith("4. Pretrained Reference"):
                out.append(
                    {
                        "classifier": "M1 Ref. Pretrained ResNet-18 Ceiling (224x224)",
                        "member": row["member"],
                        "init_type": "ImageNet-1k Pretrained",
                        "val_top1_acc": "",
                        "val_macro_f1": "",
                        "test_top1_acc": float(row["test_top1_acc"]),
                        "test_macro_f1": float(row["test_macro_f1"]),
                        "total_params": int(float(row["total_params"])),
                        "training_time_sec": float(row["training_time_sec"]),
                        "inference_ms_per_img": float(row["inference_ms_per_img"]),
                        "peak_gpu_memory_mb": float(row["peak_gpu_memory_mb"]),
                        "selected_for_step2": "",
                        "notes": "Upper ceiling reference — compared on TEST only",
                    }
                )
    return out


def compile_table_2_1_and_fig1(
    runs_dir: Path | None = None,
    tables_dir: Path | None = None,
    figures_dir: Path | None = None,
) -> dict[str, Any]:
    """Compile Table 2.1 (CSV + Markdown) and combined Fig 1 curves from run records."""
    r_dir = runs_dir if runs_dir is not None else (PROJECT_ROOT / "results" / "runs")
    t_dir = tables_dir if tables_dir is not None else (PROJECT_ROOT / "results" / "tables")
    f_dir = figures_dir if figures_dir is not None else (PROJECT_ROOT / "results" / "figures")
    t_dir.mkdir(parents=True, exist_ok=True)
    f_dir.mkdir(parents=True, exist_ok=True)

    m2_rows: list[dict[str, Any]] = []
    curve_entries: list[dict[str, Any]] = []
    missing_runs: list[str] = []

    for spec in M2_CLASSIFIER_SPECS:
        run_path = r_dir / f"{spec['run_id']}.json"
        if not run_path.exists():
            missing_runs.append(spec["run_id"])
            continue
        rec = json.loads(run_path.read_text(encoding="utf-8"))
        m = rec["metrics"]
        cfg = rec.get("config", {})
        params_total = int(m["params"]["total"]) if isinstance(m.get("params"), dict) else int(m.get("params_total", 0))
        row = {
            "classifier": spec["display_name"],
            "member": rec.get("member", ""),
            "init_type": "Random Init (64x64)",
            "val_top1_acc": float(m["val_top1_acc"]),
            "val_macro_f1": float(m["val_macro_f1"]),
            "test_top1_acc": float(m["test_top1_acc"]),
            "test_macro_f1": float(m["test_macro_f1"]),
            "total_params": params_total,
            "training_time_sec": float(rec.get("training_time_sec", 0.0)),
            "inference_ms_per_img": float(m.get("inference_ms_per_img", 0.0)),
            "peak_gpu_memory_mb": float(rec.get("peak_gpu_memory_mb", 0.0)),
            "selected_for_step2": "",
            "notes": f"Winning trial: {m.get('winning_trial_run_id', spec['run_id'])} (opt={cfg.get('optimizer')}, lr={cfg.get('lr')})",
        }
        m2_rows.append(row)
        hist = rec.get("history", [])
        if hist:
            curve_entries.append(
                {
                    "run_id": spec["run_id"],
                    "label": spec["short_label"],
                    "color": spec["color"],
                    "val_macro_f1": float(m["val_macro_f1"]),
                    "test_top1_acc": float(m["test_top1_acc"]),
                    "history": hist,
                }
            )

    # Mark the single winning M2 classifier by VAL Macro-F1
    best_m2_name = None
    if m2_rows:
        best_row = max(m2_rows, key=lambda r: float(r["val_macro_f1"]))
        best_row["selected_for_step2"] = "YES (Best VAL Macro-F1)"
        best_m2_name = best_row["classifier"]

    m1_rows = _load_m1_reference_rows(t_dir / "table_1_3_classifiers.csv")
    all_rows = m2_rows + m1_rows

    csv_path = t_dir / "table_2_1_classifiers.csv"
    if all_rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)

    md_path = t_dir / "table_2_1_classifiers.md"
    lines = [
        "# Table 2.1 — Milestone 2 Classifiers Comparison (100% Labels)",
        "",
        "| Classifier | Member | Init | Params | Time (s) | Infer (ms/img) | VRAM (MB) | VAL Acc | VAL Macro-F1 | TEST Acc | TEST Macro-F1 | Selected |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in all_rows:
        val_acc_s = f"{r['val_top1_acc']*100:.2f}%" if r["val_top1_acc"] != "" else "—"
        val_f1_s = f"{r['val_macro_f1']:.4f}" if r["val_macro_f1"] != "" else "—"
        test_acc_s = f"{r['test_top1_acc']*100:.2f}%" if r["test_top1_acc"] != "" else "—"
        test_f1_s = f"{r['test_macro_f1']:.4f}" if r["test_macro_f1"] != "" else "—"
        lines.append(
            f"| {r['classifier']} | {r['member']} | {r['init_type']} | "
            f"{r['total_params']:,} | {r['training_time_sec']:.1f} | "
            f"{r['inference_ms_per_img']:.4f} | {r['peak_gpu_memory_mb']:.1f} | "
            f"{val_acc_s} | {val_f1_s} | {test_acc_s} | {test_f1_s} | {r['selected_for_step2']} |"
        )
    if missing_runs:
        lines.append("")
        lines.append(f"> Note: Pending run records not yet on this branch: {', '.join(missing_runs)}.")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig_path = f_dir / "fig_m2_1_classifiers_curves.png"
    if curve_entries:
        fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6), dpi=180)
        best_f1 = max(c["val_macro_f1"] for c in curve_entries)
        for entry in curve_entries:
            steps = [h["step"] for h in entry["history"]]
            tr_loss = [h["train_loss"] for h in entry["history"]]
            val_f1 = [h["val_macro_f1"] for h in entry["history"]]
            is_best = abs(entry["val_macro_f1"] - best_f1) < 1e-12
            lw = 2.6 if is_best else 1.8
            tag = " [WINNER]" if is_best else ""
            lbl = f"{entry['label']} (VAL F1={entry['val_macro_f1']:.4f}, TEST={entry['test_top1_acc']*100:.1f}%){tag}"
            axes[0].plot(steps, tr_loss, color=entry["color"], lw=lw, label=lbl)
            axes[1].plot(steps, val_f1, color=entry["color"], lw=lw, label=lbl)

        axes[0].set_title("Milestone 2 Scratch Classifiers — Training Loss (Winning Trials)", fontsize=10.5, fontweight="bold")
        axes[0].set_xlabel("Training Steps (max_steps = 2,730)")
        axes[0].set_ylabel("Cross-Entropy Loss")
        axes[0].grid(True, linestyle="--", alpha=0.35)
        axes[0].legend(fontsize=7.8, loc="upper right")

        axes[1].set_title("Milestone 2 Scratch Classifiers — VAL Macro-F1 (Winning Trials)", fontsize=10.5, fontweight="bold")
        axes[1].set_xlabel("Training Steps (max_steps = 2,730)")
        axes[1].set_ylabel("VAL Macro-F1")
        axes[1].set_ylim(0.0, 1.0)
        axes[1].grid(True, linestyle="--", alpha=0.35)
        axes[1].legend(fontsize=7.8, loc="lower right")

        fig.tight_layout()
        fig.savefig(fig_path, dpi=180, bbox_inches="tight")
        plt.close(fig)

    return {
        "csv_path": str(csv_path),
        "md_path": str(md_path),
        "fig_path": str(fig_path),
        "best_m2_classifier": best_m2_name,
        "missing_runs": missing_runs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile Milestone 2 Table 2.1 and combined Fig 1 curves.")
    parser.add_argument("--runs-dir", type=Path, default=PROJECT_ROOT / "results" / "runs")
    parser.add_argument("--tables-dir", type=Path, default=PROJECT_ROOT / "results" / "tables")
    parser.add_argument("--figures-dir", type=Path, default=PROJECT_ROOT / "results" / "figures")
    args = parser.parse_args()
    res = compile_table_2_1_and_fig1(
        runs_dir=args.runs_dir,
        tables_dir=args.tables_dir,
        figures_dir=args.figures_dir,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
