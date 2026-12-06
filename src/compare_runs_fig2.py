"""Step 2B (Mohammed): combined Fig 2 -- reconstruction-error curves of ALL runs on one figure.
(src/autoencoder.py already makes one Fig 2 per run; this overlays them for the report.)

Usage: python -m src.compare_runs_fig2
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.make_table_1_2 import RUNS
from src.utils import PROJECT_ROOT


def main() -> None:
    runs_dir = PROJECT_ROOT / "results" / "runs"
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for rid, label in RUNS:
        p = runs_dir / f"{rid}.json"
        if not p.exists():
            continue
        h = json.loads(p.read_text(encoding="utf-8"))["history"]
        ep = range(1, len(h["val_mse"]) + 1)
        a1.plot(ep, h["val_mse"], label=label, linewidth=1.8)
        a2.plot(ep, h["train_mse"], label=label, linewidth=1.8)
    a1.set(title="VAL reconstruction error (clean pictures)", xlabel="epoch", ylabel="MSE per pixel", yscale="log")
    a2.set(title="TRAIN reconstruction error (vs clean target)", xlabel="epoch", ylabel="MSE per pixel", yscale="log")
    for a in (a1, a2):
        a.grid(alpha=.3)
    handles, labels = a1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)  # below the plots: overlaps no curve
    fig.subplots_adjust(bottom=0.24)
    out = PROJECT_ROOT / "results" / "figures" / "fig2_all_runs_curves.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
