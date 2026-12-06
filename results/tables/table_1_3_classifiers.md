| Classifier (100% TRAIN Labels) | VAL Top-1 Acc | VAL Macro-F1 | TEST Top-1 Acc | TEST Macro-F1 | Trainable / Total Params | Train Time (s) | Inference (ms/img) | Peak GPU Mem (MB) | GPU | Best Non-Pretrained |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1A. Frozen Encoder + Linear Probe (d=256) | 43.85% | 0.4228 | **38.00%** | **0.3598** | 2,570 / 2,193,674 | 2.63 | 0.0465 | 8.3 | NVIDIA GeForce RTX 4070 Laptop GPU |  |
| 1B. Frozen Encoder + 1-Hidden-Layer MLP Probe (d=256->256->10) | 52.54% | 0.5203 | **48.00%** | **0.4711** | 68,362 / 2,259,466 | 2.07 | 0.0471 | 10.2 | NVIDIA GeForce RTX 4070 Laptop GPU |  |
| 2. Fine-Tuned Encoder + MLP Head (End-to-End) | 69.62% | 0.6954 | **65.40%** | **0.6499** | 2,225,290 / 2,225,290 | 251.54 | 0.2716 | 274.1 | Quadro P1000 |  |
| 3. Supervised Baseline (Same Encoder + MLP Head, Random Init) | 71.15% | 0.7106 | **70.20%** | **0.7012** | 2,225,290 / 2,225,290 | 249.87 | 0.1933 | 274.1 | Quadro P1000 | YES (Fig 5) |
| 4. Pretrained Reference Ceiling: ImageNet-1k ResNet-18 (input 224x224) | 97.62%* | 0.9761* | **96.80%** | **0.9681** | 11,181,642 / 11,181,642 | 327.25 | 0.7408 | 3276.4 | NVIDIA GeForce RTX 3060 |  |

*Note (`*`): ImageNet-1k pretrained ResNet-18 saw all ILSVRC-2012 training images (which include Team T27 `TRAIN` and `VAL`) during pretraining, so its `VAL` scores are optimistic. It is treated strictly as an upper reference ceiling and compared with Team T27 models on **`TEST` only**.*
