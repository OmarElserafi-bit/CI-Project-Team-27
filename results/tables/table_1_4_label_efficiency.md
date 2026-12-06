| Classifier | 100% VAL Acc | 100% VAL Macro-F1 | 10% VAL Acc (Mean ± SD) | 10% VAL Macro-F1 (Mean ± SD) | 100% TEST Acc | 100% TEST Macro-F1 | 10% TEST Acc (Mean ± SD) | 10% TEST Macro-F1 (Mean ± SD) | TEST Macro-F1 Drop |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1A. Frozen Encoder + Linear Probe | 43.85% | 0.4228 | 34.49% ± 0.29% | 0.3273 ± 0.0029 | 38.00% | 0.3598 | **33.00% ± 0.87%** | **0.3102 ± 0.0072** | -0.0496 |
| 2. Fine-Tuned Encoder + MLP Head | 69.62% | 0.6954 | 53.21% ± 0.27% | 0.5304 ± 0.0028 | 65.40% | 0.6499 | **51.27% ± 3.59%** | **0.5102 ± 0.0354** | -0.1398 |
| 3. Supervised Baseline (Random Init) | 71.15% | 0.7106 | 55.46% ± 0.96% | 0.5570 ± 0.0087 | 70.20% | 0.7012 | **56.60% ± 2.11%** | **0.5647 ± 0.0188** | -0.1365 |

### 3-Seed Statistical Spread Verdicts (`|Mean_A - Mean_B| > max(SD_A, SD_B)`, `ddof=1`)
- **2 (Fine-Tuned) vs 1A (Linear Probe)**: VAL Macro-F1 gap `0.2031` vs max SD `0.0029` -> `REAL DIFFERENCE`; TEST Macro-F1 gap `0.2000` vs max SD `0.0354` -> `REAL DIFFERENCE`.
- **3 (Supervised Baseline) vs 2 (Fine-Tuned)**: VAL Macro-F1 gap `0.0266` vs max SD `0.0087` -> `REAL DIFFERENCE`; TEST Macro-F1 gap `0.0545` vs max SD `0.0354` -> `REAL DIFFERENCE`.
- **3 (Supervised Baseline) vs 1A (Linear Probe)**: VAL Macro-F1 gap `0.2297` vs max SD `0.0087` -> `REAL DIFFERENCE`; TEST Macro-F1 gap `0.2545` vs max SD `0.0188` -> `REAL DIFFERENCE`.
