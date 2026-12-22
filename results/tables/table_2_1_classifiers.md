# Table 2.1 — Milestone 2 Classifiers Comparison (100% Labels)

| Classifier | Member | Init | Params | Time (s) | Infer (ms/img) | VRAM (MB) | VAL Acc | VAL Macro-F1 | TEST Acc | TEST Macro-F1 | Selected |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| M2-1. Residual Network (SmallResNet64, Scratch) | Omar | Random Init (64x64) | 2,797,610 | 518.2 | 0.5333 | 1384.2 | 83.62% | 0.8367 | 85.60% | 0.8548 |  |
| M2-2. Efficient Network (SmallEfficientNet64, Scratch) | Moaz | Random Init (64x64) | 789,066 | 461.2 | 0.3859 | 4011.6 | 87.23% | 0.8723 | 85.80% | 0.8569 | YES (Best VAL Macro-F1) |
| M2-3. Vision Transformer (SmallViT64, Scratch) | Youssef | Random Init (64x64) | 2,721,226 | 178.6 | 0.2972 | 802.7 | 71.23% | 0.7129 | 68.40% | 0.6835 |  |
| M1 Ref. Fine-Tuned Encoder + MLP Head | Hazem | M1 AE Encoder (d=256) | 2,225,290 | 251.5 | 0.1120 | 274.1 | 69.62% | 0.6954 | 65.40% | 0.6499 |  |
| M1 Ref. Supervised Baseline CNN (Random Init) | Hazem | Random Init (M1 3-layer CNN) | 2,225,290 | 249.9 | 0.0703 | 274.1 | 71.15% | 0.7106 | 70.20% | 0.7012 |  |
| M1 Ref. Pretrained ResNet-18 Ceiling (224x224) | Youssef | ImageNet-1k Pretrained | 11,181,642 | 327.2 | 0.7408 | 3276.4 | — | — | 96.80% | 0.9681 |  |
