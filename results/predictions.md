# Pre-Run Predictions Log (`results/predictions.md`)

> Pre-study hypotheses committed prior to executing each experimental study.

---

## Study 1: Milestone 1 — Four Autoencoder Runs (Table 1.2)
- **Authors:** Omar & Mohammed
- **Status:** Committed prior to executing `ae_run1_default` through `ae_run4_denoising`
- **Predictions:**
  1. **Latent Size (`d = 16/32` vs `d = 64` vs `d = 128/256`):** We expect `VAL` reconstruction MSE to decrease monotonically as latent dimensionality increases (`d=128/256` lowest MSE, `d=16/32` highest MSE) because a wider bottleneck retains more spatial and colour detail from the `12,288` input pixel values. However, overly wide bottlenecks risk memorizing pixel noise rather than compact semantic structure.
  2. **Run 4 (Denoising Autoencoder, `d = 64`, Gaussian noise $\sigma = 0.1$ on input only):** We expect Run 4 to yield slightly higher clean `VAL` reconstruction MSE than Run 1 (default `d = 64`) on fine high-frequency textures, because it must reconstruct from corrupted inputs, while learning more robust features for latent-space structure (Step 3) and downstream classification (Step 4).
  3. **Training Time & Peak GPU Memory:** We expect peak VRAM to remain well under 1.5 GB on an RTX 3060 (6 GB) across all 4 runs, with only minor increases when scaling the dense bottleneck (`8192 -> latent_dim -> 8192`).
  4. **Step 3A Latent Map & Class Overlap (Team T27):** Because a pixel-MSE autoencoder primarily encodes global colour, background, and coarse layout rather than fine class labels, we predict strong overlap between visually similar breeds (`2: silky terrier` and `3: soft-coated wheaten terrier`) and among outdoor/sky/foliage classes (`0: magpie`, `1: bustard`, `4: bee`, `5: bell cote`), whereas indoor or distinctive-palette classes (`7: oscilloscope`, `9: ice cream`) should separate somewhat more cleanly.

---

## Study 2: Milestone 1 — Frozen Encoder Probes & 10% Label Efficiency (Tables 1.3 & 1.4)
- **Authors:** Moaz *(Frozen Encoder Probes — Step 4A)* & Hazem *(Fine-Tuned & Supervised Baseline — Step 4B)*
- **Status:** Committed prior to executing `probe_*`, `m1_c2_finetuned`, and `m1_c3_random_init` on the chosen `ae_run3_latent256` encoder (`d = 256`)
- **Predictions (Moaz — Classifier 1 Frozen Probes):**
  1. **Linear Probe vs. MLP Probe at 100% Labels (Table 1.3):** Because `ae_run3_latent256` was trained purely for pixel-MSE reconstruction without labels, its 256-D latent codes encode global colour, background, and coarse silhouettes rather than linearly separable semantic boundaries. Therefore, I expect the **1-hidden-layer MLP Probe (ReLU)** to outperform the **Linear Probe** by roughly **+4 to +10 percentage points** on `VAL` Top-1 Accuracy and Macro-F1, as its non-linearity can separate curved class manifolds.
  2. **Absolute Accuracy Range for Frozen Probes:** Given the visual overlap already observed in Fig 4A (`2: silky terrier` vs `3: soft-coated wheaten terrier`, and outdoor wildlife classes), I expect the frozen Linear Probe at 100% labels to land around **30–45% VAL accuracy** and the MLP Probe around **38–55% VAL accuracy** — clearly above 10% random chance, confirming the unsupervised encoder captured useful visual features, but well below end-to-end fine-tuning and the pretrained ResNet-18 ceiling.
  3. **Linear Probe at 10% Labels (3 Seeds — Table 1.4):** Because the Linear Probe has only `256 × 10 + 10 = 2,570` trainable parameters (very low capacity / low overfitting risk) and uses features already learned from 100% of `TRAIN` without labels, I expect its accuracy to drop **modestly** (roughly **3–8 percentage points**) when moving from 100% to 10% labels, with low variance across the 3 seeds (`SD < 2–3%`). Compared against a random-init CNN trained from scratch on only 1,170 labelled images, the frozen Linear Probe should degrade much less gracefully (smaller 100% → 10% drop), demonstrating where unsupervised pretraining helps in low-label regimes.
  4. **What Would Change the Prediction:** If the Linear Probe matches or beats the MLP Probe, it would mean the 256-D autoencoder space is already mostly linearly separable (or the MLP is overfitting the 256-D latent vectors without stronger dropout/weight decay).
- **Predictions (Hazem — Classifier 2 Fine-Tuned vs Classifier 3 Random-Init Baseline):**
  1. **100% Labels (Classifier 2 vs Classifier 3):** With all 11,700 labelled `TRAIN` images (1,170 per class), Classifier 3 (Supervised Baseline from random weights) can learn task-specific features directly from labels and should perform competitively with, or close to, Classifier 2 (Fine-Tuned Encoder), provided both use identical architecture and `max_steps = 2730`.
  2. **10% Labels (Classifier 2 vs Classifier 3 — Slide 36):** With only 1,170 labelled `TRAIN` images (117 per class), the **2 vs 3** gap will widen in favour of Classifier 2 (Fine-Tuned Encoder). Classifier 3 starts from random weights and is prone to overfitting on 117 images/class, whereas Classifier 2 starts from convolutional features already learned on 100% unlabelled `TRAIN` images (`ae_run3_latent256_best.pt`).
  3. **Differential Learning Rates:** Using $\text{lr}_{\text{encoder}} < \text{lr}_{\text{head}}$ (e.g. `3e-4` vs `1e-3`) for Classifier 2 will outperform equal high learning rates by preserving pretrained edge/texture filters while the freshly initialised head adapts.
  4. **What Would Change the Prediction:** If Classifier 3 matches or beats Classifier 2 at 10% labels, it would indicate that pixel-MSE autoencoder features (`d=256`) were too reconstruction-oriented or that `lr_encoder` was too high and overwrote the pretrained weights early.

---

## Study 2b: Milestone 1 — Step 4C Pretrained Reference (`ResNet-18` Ceiling), 3-Seed Significance & Confusion Matrix Analysis (Tables 1.3, 1.4 & Figure 5)
- **Author:** Youssef Khayrat *(Pretrained Reference Ceiling, Step-Budget Evaluation & Confusion Analysis — Step 4C)*
- **Status:** Committed prior to executing `m1_c4_resnet18_*` trials and `TEST` confusion matrix analysis
- **Predictions (Youssef Khayrat):**
  1. **Pretrained ResNet-18 Ceiling vs. Scratch / AE Classifiers (`TEST` Only — Table 1.3):** Because `ResNet-18` (`11.18 M` parameters with residual skip connections) was pretrained on all `1.28 M` ILSVRC-2012 training images across `1,000` classes — which directly include our 10 classes' `TRAIN` (`11,700`) and `VAL` (`1,300`) images — its `VAL` scores are contaminated/optimistic and cannot be used for model comparison. Evaluated strictly as an upper reference ceiling on the unseen `500`-image `TEST` split under the exact same `2,730`-step budget and `64 × 64` augmentation rule, I expect fine-tuned `ResNet-18` to reach **82–93% `TEST` Top-1 Accuracy and Macro-F1** (roughly **+12 to +22 percentage points** above our 3-block scratch/fine-tuned `ConvEncoder` models at `~65–70%`).
  2. **Input Resolution (`64 × 64` Direct vs. `224 × 224` Bilinear Upsampling Inside Forward):** Standard ImageNet `ResNet-18` uses a `7 × 7, stride=2` conv + `3 × 3, stride=2` MaxPool stem (total stride `32`), collapsing a `64 × 64` input down to a `2 × 2` final feature map before global average pooling, whereas bilinearly upsampling `64 × 64 → 224 × 224` preserves a `7 × 7` spatial grid aligned with the receptive fields of the pretrained `7 × 7` filters. I predict `224 × 224` upsampling with differential learning rates ($\text{lr}_{\text{backbone}} < \text{lr}_{\text{head}}$, e.g. `1e-4` vs `1e-3`) will outperform direct `64 × 64` input by **+5 to +12 percentage points**, at the cost of roughly `5–7×` higher training time and peak GPU memory.
  3. **Expected Classifier Ranking on `TEST` (`100%` Labels):** `Pretrained ResNet-18 Ceiling` $\gg$ `Classifier 2 (Fine-Tuned Encoder)` $\approx$ `Classifier 3 (Supervised Baseline)` $>$ `Classifier 1B (MLP Probe)` $>$ `Classifier 1A (Linear Probe)`.
  4. **Most-Confused Pair in Figure 5 (`TEST` Confusion Matrix of Best `VAL` Non-Pretrained Classifier):** Inspecting our Team T27 classes (`0: magpie`, `1: bustard`, `2: silky terrier`, `3: soft-coated wheaten terrier`, `4: bee`, `5: bell cote`, `6: flute`, `7: oscilloscope`, `8: soccer ball`, `9: ice cream`), I predict the single most confused class pair on `TEST` will be **`2: silky terrier` $\leftrightarrow$ `3: soft-coated wheaten terrier`**, because both are long-haired terrier dog breeds with very similar facial proportions, fur textures, and indoor/grass poses at `64 × 64` resolution (consistent with their high latent k-NN overlap in Step 3A). Secondary confusion may appear between the two bird classes (`0: magpie` vs `1: bustard`) or slender indoor objects (`6: flute` vs `7: oscilloscope`).
  5. **What Would Change the Prediction:** If direct `64 × 64` matches `224 × 224`, it would mean `64 × 64` contains no high-frequency information recoverable by bilinear interpolation and `AdaptiveAvgPool2d(1, 1)` adapts cleanly to `2 × 2` grids within `2,730` steps.

---

## Study 3: Milestone 2 — Advanced Classifiers & Optimisers (Tables 2.1 & 2.2)
- **Authors:** *(To be completed and committed by Team T27 prior to Milestone 2)*
- **Predictions:** *(Pending)*

---

## Study 1b: Milestone 1 — Step 2B Detail: Runs 2-4 & VAE Study (Mohammed)
- **Author:** Mohammed
- **Status:** Committed prior to executing `ae_run2_latent16`, `ae_run3_latent256`, `ae_run4_denoising` and `ae_vae_bonus`
- **Setup:** Same as Run 1 (30 epochs, batch 128, lr 1e-3, Adam, seed 42); each run changes only the settings in its config. Fixed measure: per-pixel MSE on `VAL`, clean input, best epoch.
- **Predicted ordering of `VAL` MSE (best to worst):** Run 3 (`d=256`) < Run 1 (`d=64`, known `0.014546`) ≈ Run 4 (denoising) < Run 2 (`d=16`) < VAE.
- **Run 2 (`d=16`):** Higher MSE than Run 1, roughly 20–60 % worse. Squeezing `12,288` numbers into `16` discards more detail; gains shrink as `d` grows (`16 -> 64` helps more than `64 -> 256`).
- **Run 3 (`d=256`):** Lower MSE than Run 1, roughly 10–35 % better; predicted winner by `VAL` error. Caveat: lower error does not guarantee more useful codes for classification.
- **Run 4 (denoising, `sigma = 0.1`):** Equal to or slightly worse than Run 1 on clean `VAL` (0–15 % worse): harder task, same epoch budget. It could tie if the noise acts as a mild regulariser.
- **VAE (`beta = 1.0`, 5 warm-up epochs):** Higher reconstruction MSE than the plain autoencoder (extra KL objective and sampling blur), roughly 20–100 % worse; only part of the `64` latent units stay active (about 15–45), with a risk of posterior collapse if `beta` is too strong.
- **Time / memory:** Nearly identical across runs (the convolution layers dominate and are shared); parameters change: about `0.46 M` (`d=16`), `1.24 M` (`d=64`), `4.39 M` (`d=256`); the VAE has an extra `logvar` layer.
- **What would change the prediction:** Run 4 beating Run 1 would mean noise acted as a regulariser; Run 3 not being best would suggest 30 epochs is too short for the larger dense layers.
