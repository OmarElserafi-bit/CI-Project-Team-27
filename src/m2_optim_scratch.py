"""
Milestone 2 — Step 2, From-Scratch Optimiser Update Rule (Omar Elserafi, Team T27):
Manual PyTorch Implementation of `AdamW` + Step-by-Step Verification Against `torch.optim.AdamW`.

Directly satisfies Milestone 2 Autoencoder Slides (Slide 19):
  - "The AdamW update rule, however, is implemented by the team in a few lines."
  - "On a small problem, it is shown to produce the same weights as the library version, step by step."
  - "Every line of the implementation may be examined in the oral."

Exact decoupled weight-decay AdamW math (Loshchilov & Hutter, 2019) at step t = 1, 2, ...:
  1. Decoupled weight decay : p  <-  p * (1 - lr * weight_decay)
  2. First moment (mean)    : m  <-  beta1 * m + (1 - beta1) * g
  3. Second moment (var)    : v  <-  beta2 * v + (1 - beta2) * (g * g)
  4. Bias-corrected moments : m_hat = m / (1 - beta1^t),   v_hat = v / (1 - beta2^t)
  5. Parameter update       : p  <-  p - lr * m_hat / (sqrt(v_hat) + eps)
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any, Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from src.utils import PROJECT_ROOT


class ScratchAdamW(torch.optim.Optimizer):
    """
    Minimal, transparent, line-by-line implementation of AdamW (decoupled weight decay).
    Every step matches `torch.optim.AdamW(..., amsgrad=False, maximize=False)` up to
    floating-point rounding error (~1e-7 in FP32).
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError(f"Invalid betas: {betas}")
        if eps < 0.0:
            raise ValueError(f"Invalid eps: {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")

        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad

                # Lazy state initialization for each parameter tensor
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)       # First moment m_t
                    state["exp_avg_sq"] = torch.zeros_like(p)    # Second moment v_t

                state["step"] += 1
                t = state["step"]
                m = state["exp_avg"]
                v = state["exp_avg_sq"]

                # 1) Decoupled weight decay (applied directly to weights, NOT added to gradient)
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)

                # 2) Update biased first moment estimate: m_t = beta1 * m_{t-1} + (1 - beta1) * g_t
                m.mul_(beta1).add_(grad, alpha=1.0 - beta1)

                # 3) Update biased second raw moment: v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2
                v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                # 4) Bias correction terms
                bias_correction1 = 1.0 - beta1 ** t
                bias_correction2 = 1.0 - beta2 ** t
                step_size = lr / bias_correction1
                denom = (v.sqrt() / math.sqrt(bias_correction2)).add_(eps)

                # 5) Parameter update: p <- p - step_size * m_t / (sqrt(v_hat_t) + eps)
                p.addcdiv_(m, denom, value=-step_size)

        return loss


def verify_scratch_adamw_matches_pytorch(
    steps: int = 60,
    lr: float = 0.05,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    weight_decay: float = 0.01,
    seed: int = 42,
    save_csv: Path | None = None,
    save_fig: Path | None = None,
) -> dict[str, Any]:
    """
    Train two identically initialized small MLPs on a deterministic synthetic problem for `steps`
    updates — one with `torch.optim.AdamW` and one with `ScratchAdamW` — and compare every single
    weight tensor step by step (Slide 19 verification).
    """
    torch.manual_seed(seed)
    x = torch.randn(32, 8, dtype=torch.float32)
    y = torch.randint(0, 4, (32,), dtype=torch.long)

    def make_small_model() -> nn.Sequential:
        torch.manual_seed(seed + 100)
        return nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, 4),
        )

    model_lib = make_small_model()
    model_own = make_small_model()

    # Confirm exact identical starting weights
    for p_l, p_o in zip(model_lib.parameters(), model_own.parameters()):
        assert torch.equal(p_l, p_o), "Initial weights must match identically."

    opt_lib = torch.optim.AdamW(model_lib.parameters(), lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
    opt_own = ScratchAdamW(model_own.parameters(), lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    rows: list[dict[str, float | int]] = []
    max_diff_overall = 0.0

    for step in range(1, steps + 1):
        opt_lib.zero_grad()
        loss_lib = criterion(model_lib(x), y)
        loss_lib.backward()
        opt_lib.step()

        opt_own.zero_grad()
        loss_own = criterion(model_own(x), y)
        loss_own.backward()
        opt_own.step()

        # Track one specific scalar weight (layer 0 weight[0, 0]) + max diff over ALL parameters
        w_lib = float(model_lib[0].weight[0, 0].item())
        w_own = float(model_own[0].weight[0, 0].item())
        w_diff = abs(w_lib - w_own)

        step_max_diff = max(
            float((p_l - p_o).abs().max().item())
            for p_l, p_o in zip(model_lib.parameters(), model_own.parameters())
        )
        max_diff_overall = max(max_diff_overall, step_max_diff)

        rows.append(
            {
                "step": step,
                "library_weight": w_lib,
                "own_weight": w_own,
                "tracked_weight_diff": w_diff,
                "max_all_params_diff": step_max_diff,
                "loss_lib": float(loss_lib.item()),
                "loss_own": float(loss_own.item()),
            }
        )

    if save_csv is not None:
        save_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(save_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    if save_fig is not None:
        save_fig.parent.mkdir(parents=True, exist_ok=True)
        step_ids = [r["step"] for r in rows]
        lib_vals = [r["library_weight"] for r in rows]
        own_vals = [r["own_weight"] for r in rows]
        signed_diffs = [(r["own_weight"] - r["library_weight"]) * 1e7 for r in rows]

        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(8.8, 5.4), dpi=180, gridspec_kw={"height_ratios": [2.4, 1.0]}, sharex=True
        )
        ax1.plot(step_ids, lib_vals, color="#1D3557", lw=2.6, label="library torch.optim.AdamW")
        ax1.plot(step_ids, own_vals, color="#D95F02", lw=2.0, linestyle="--", label="own ScratchAdamW implementation")
        ax1.set_ylabel("Tracked Weight Value w[0, 0]")
        ax1.set_title(
            f"ScratchAdamW vs. torch.optim.AdamW — Step-by-Step Verification "
            f"(max |Δw| across all params = {max_diff_overall:.2e})",
            fontsize=10.2,
            fontweight="bold",
        )
        ax1.grid(True, linestyle="--", alpha=0.35)
        ax1.legend(loc="best", fontsize=9.0)

        ax2.plot(step_ids, signed_diffs, color="#2A9D8F", lw=1.6)
        ax2.axhline(0.0, color="#64748B", lw=0.9, linestyle=":")
        ax2.set_xlabel("Optimiser Step")
        ax2.set_ylabel("Diff (× 1e-7)")
        ax2.grid(True, linestyle="--", alpha=0.35)

        fig.tight_layout()
        fig.savefig(save_fig, dpi=180, bbox_inches="tight")
        plt.close(fig)

    return {
        "steps": steps,
        "max_diff_overall": max_diff_overall,
        "final_loss_lib": rows[-1]["loss_lib"],
        "final_loss_own": rows[-1]["loss_own"],
        "passed": bool(max_diff_overall < 1e-5),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify ScratchAdamW against torch.optim.AdamW (Slide 19)")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--wd", type=float, default=0.01)
    parser.add_argument(
        "--csv",
        type=Path,
        default=PROJECT_ROOT / "results" / "tables" / "m2_scratch_adamw_verification.csv",
    )
    parser.add_argument(
        "--fig",
        type=Path,
        default=PROJECT_ROOT / "results" / "figures" / "fig_m2_scratch_adamw_match.png",
    )
    args = parser.parse_args()

    res = verify_scratch_adamw_matches_pytorch(
        steps=args.steps,
        lr=args.lr,
        weight_decay=args.wd,
        save_csv=args.csv,
        save_fig=args.fig,
    )
    print(f"ScratchAdamW Verification ({res['steps']} steps): max |Δw| = {res['max_diff_overall']:.3e} | PASSED={res['passed']}")
    for s in [1, 2, 3, 10, 30, args.steps]:
        r = res["rows"][s - 1]
        print(
            f"  step {r['step']:2d} | lib={r['library_weight']:+.6f} | "
            f"own={r['own_weight']:+.6f} | diff={r['tracked_weight_diff']:.2e} | "
            f"all_params_max={r['max_all_params_diff']:.2e}"
        )


if __name__ == "__main__":
    main()
