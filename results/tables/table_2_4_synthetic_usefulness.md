# Table 2.4 — Usefulness of Generated Images at 10% Labels (Step 5)

- **Classifier:** `SmallEfficientNet64` (`effnet`, random init, dropout=0.1)
- **Optimiser:** `sgd_nesterov` (`lr=0.05`, cosine schedule, `max_steps=2730`)
- **Generator:** `ae_run3_latent256_best.pt` (lower-FID generator from Table 2.3; per-class `ledoit` Gaussians fitted on **10% labelled TRAIN codes only**)

## Summary (3-Seed Mean ± SD)

| Setting | Real Images | Generated Images | VAL Acc (%) | VAL Macro-F1 | TEST Acc (%) | TEST Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| Ratio 0 (Real 10% Only) | 1,170 | 0 | 64.56 ± 0.52 | 0.6456 ± 0.0038 | 64.93 ± 3.42 | 0.6460 ± 0.0341 |
| Ratio 1 (Real 10% + 1× Generated) | 1,170 | 1,170 | 62.62 ± 0.58 | 0.6258 ± 0.0067 | 59.80 ± 1.56 | 0.5968 ± 0.0154 |

## Statistical Significance Rule (`|Mean_1 - Mean_0| > max(SD_1, SD_0)`)

- **VAL Macro-F1:** `Δ = -0.0197`, `|Δ| = 0.0197` vs `max(SD) = 0.0067` → **REAL DIFFERENCE**
- **TEST Macro-F1:** `Δ = -0.0492`, `|Δ| = 0.0492` vs `max(SD) = 0.0341` → **REAL DIFFERENCE**

## Per-Seed Breakdown (6 Runs)

| Run ID | Ratio | Seed | Best Step | Time (s) | VAL Acc | VAL Macro-F1 | TEST Acc | TEST Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `m2_step5_ratio0_seed42` | 0 | 42 | 1820 | 390.1 | 64.38% | 0.6452 | 61.00% | 0.6067 |
| `m2_step5_ratio0_seed123` | 0 | 123 | 2730 | 419.0 | 65.15% | 0.6495 | 67.20% | 0.6674 |
| `m2_step5_ratio0_seed999` | 0 | 999 | 2457 | 416.7 | 64.15% | 0.6420 | 66.60% | 0.6639 |
| `m2_step5_ratio1_seed42` | 1 | 42 | 2548 | 436.1 | 63.15% | 0.6317 | 59.00% | 0.5900 |
| `m2_step5_ratio1_seed123` | 1 | 123 | 2457 | 436.2 | 62.00% | 0.6185 | 58.80% | 0.5860 |
| `m2_step5_ratio1_seed999` | 1 | 999 | 2639 | 437.1 | 62.69% | 0.6274 | 61.60% | 0.6145 |
