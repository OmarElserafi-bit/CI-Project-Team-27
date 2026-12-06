"""Step 2B (Mohammed): build Table 1.2 (autoencoder runs) from results/runs/*.json written by src/autoencoder.py.

Chosen run = lowest VAL reconstruction MSE among the four REQUIRED runs (Run 1-4). The VAE is a bonus: it is
listed but not eligible unless --chosen is given. Same fixed measure (MSE per pixel on VAL, clean input) in all runs.

Usage: python -m src.make_table_1_2 [--chosen ae_run3_latent256]
"""
from __future__ import annotations

import argparse
import csv
import json

from src.utils import PROJECT_ROOT

RUNS = [
    ("ae_run1_default", "Run 1: default (d=64)"),
    ("ae_run2_latent16", "Run 2: latent size 16"),
    ("ae_run3_latent256", "Run 3: latent size 256"),
    ("ae_run4_denoising", "Run 4: denoising (noise on input only)"),
    ("ae_vae_bonus", "VAE bonus (mu/logvar + beta*KL)"),
]
HEAD = ["Run", "Latent size", "VAL recon MSE", "Best epoch", "Train time (s)", "Peak GPU mem (MB)",
        "Parameters", "Active units", "GPU", "Chosen"]


def main(chosen: str | None = None) -> None:
    runs_dir = PROJECT_ROOT / "results" / "runs"
    recs = {rid: json.loads((runs_dir / f"{rid}.json").read_text(encoding="utf-8"))
            for rid, _ in RUNS if (runs_dir / f"{rid}.json").exists()}
    if not recs:
        raise SystemExit("No run records in results/runs/. Train the runs first.")
    eligible = [r for r in recs if r != "ae_vae_bonus"]
    chosen = chosen or (min(eligible, key=lambda r: recs[r]["metrics"]["val_recon_mse"]) if eligible else None)

    rows = []
    for rid, label in RUNS:
        if rid not in recs:
            continue
        r, m = recs[rid], recs[rid]["metrics"]
        rows.append([label, m["latent_dim"], f"{m['val_recon_mse']:.6f}", m["best_epoch"],
                     f"{r['training_time_sec']:.1f}", f"{r['peak_gpu_memory_mb']:.0f}", f"{m['num_parameters']:,}",
                     f"{m['active_latent_units']}/{m['latent_dim']}", r.get("gpu", "?"),
                     "<-- chosen" if rid == chosen else ""])
    out = PROJECT_ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "table_1_2_autoencoder_runs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(HEAD); w.writerows(rows)
    md = ["| " + " | ".join(HEAD) + " |", "|" + "---|" * len(HEAD)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    gpus = sorted({r.get("gpu", "?") for r in recs.values()})
    md += ["", f"Fixed error measure: MSE per pixel on VAL (pixels in [0,1]); weights from the best epoch. Chosen: **{chosen}** "
               "(lowest VAL MSE among Runs 1-4). Same epochs/batch/lr/seed in every run.",
           f"GPUs used: {', '.join(gpus)}" + ("  **(different GPUs: compare training time / memory with care)**" if len(gpus) > 1 else "")]
    (out / "table_1_2_autoencoder_runs.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--chosen")
    main(ap.parse_args().chosen)
