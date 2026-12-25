# Table 2.4 — Usefulness of Generated Images at 10% Labels (Step 5)

- **Classifier:** `SmallEfficientNet64` (`effnet`, random init, dropout=0.1)
- **Optimiser:** `sgd_nesterov` (`lr=0.1`, cosine schedule, `max_steps=2730`)
- **Generator:** `ae_run3_latent256_best.pt` (lower-FID generator from Table 2.3; per-class `ledoit` Gaussians fitted on **10% labelled TRAIN codes only**)

## Summary (3-Seed Mean ± SD)

| Setting | Real Images | Generated Images | VAL Acc (%) | VAL Macro-F1 | TEST Acc (%) | TEST Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| Ratio 0 (Real 10% Only) | 1,170 | 0 | 67.08 ± 3.15 | 0.6709 ± 0.0308 | 66.27 ± 1.70 | 0.6608 ± 0.0165 |
| Ratio 1 (Real 10% + 1× Generated) | 1,170 | 1,170 | 63.64 ± 0.44 | 0.6355 ± 0.0037 | 61.73 ± 0.61 | 0.6160 ± 0.0075 |

## Statistical Significance Rule (`|Mean_1 - Mean_0| > max(SD_1, SD_0)`)

- **VAL Macro-F1:** `Δ = -0.0354`, `|Δ| = 0.0354` vs `max(SD) = 0.0308` → **REAL DIFFERENCE**
- **TEST Macro-F1:** `Δ = -0.0449`, `|Δ| = 0.0449` vs `max(SD) = 0.0165` → **REAL DIFFERENCE**

## Per-Seed Breakdown (6 Runs)

| Run ID | Ratio | Seed | Best Step | Time (s) | VAL Acc | VAL Macro-F1 | TEST Acc | TEST Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `m2_step5_ratio0_seed42` | 0 | 42 | 2639 | 421.8 | 63.92% | 0.6400 | 65.00% | 0.6489 |
| `m2_step5_ratio0_seed123` | 0 | 123 | 2639 | 422.7 | 70.23% | 0.7016 | 68.20% | 0.6797 |
| `m2_step5_ratio0_seed999` | 0 | 999 | 2457 | 422.7 | 67.08% | 0.6710 | 65.60% | 0.6538 |
| `m2_step5_ratio1_seed42` | 1 | 42 | 2548 | 442.7 | 64.15% | 0.6398 | 61.60% | 0.6146 |
| `m2_step5_ratio1_seed123` | 1 | 123 | 2002 | 442.5 | 63.38% | 0.6335 | 62.40% | 0.6241 |
| `m2_step5_ratio1_seed999` | 1 | 999 | 2275 | 442.4 | 63.38% | 0.6333 | 61.20% | 0.6092 |
