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
  2. **10% Labels (Classifier 2 vs Classifier 3):** With only 1,170 labelled `TRAIN` images (117 per class), the **2 vs 3** gap will widen in favour of Classifier 2 (Fine-Tuned Encoder). Classifier 3 starts from random weights and is prone to overfitting on 117 images/class, whereas Classifier 2 starts from convolutional features already learned on 100% unlabelled `TRAIN` images (`ae_run3_latent256_best.pt`).
  3. **Differential Learning Rates:** Using $\text{lr}_{\text{encoder}} < \text{lr}_{\text{head}}$ (e.g. `3e-4` vs `1e-3`) for Classifier 2 will outperform equal high learning rates by preserving pretrained edge/texture filters while the freshly initialised head adapts.
  4. **What Would Change the Prediction:** If Classifier 3 matches or beats Classifier 2 at 10% labels, it would indicate that pixel-MSE autoencoder features (`d=256`) were too reconstruction-oriented or that `lr_encoder` was too high and overwrote the pretrained weights early.

---

## Study 3: Milestone 2 — Step 1: Three Advanced Classifiers from Scratch (Table 2.1)
- **Authors:** Omar *(Residual Network — `SmallResNet64`)*, Moaz *(Efficient Network — `SmallEfficientNet64`)*, & Youssef *(Vision Transformer — `SmallViT64`)*
- **Status:** Committed prior to executing `m2_resnet_trial1..4` (Omar), `m2_effnet_trial1..4` (Moaz), and `m2_vit_trial1..4` (Youssef)
- **Setup:** All three architectures adapted to `64×64` RGB, trained from **random initialization** (zero pretrained weights) at 100% labels under the Milestone 1 fair rules (`max_steps = 2730`, `batch_size = 128`, `eval_every_steps = 91`, `patience = 8` on `VAL` Macro-F1, `RandomHorizontalFlip + RandomCrop(64, pad=4)` + `TRAIN`-only normalization, `≤ 4` hyperparameter trials per model per Milestone 2 Autoencoder Slides).
- **Predictions (Omar):**
  1. **Expected Winner Across the 3 Families (`VAL` Macro-F1):** **Residual Network (`SmallResNet64`, ~2.8M params) > Efficient Network (MobileNet/EfficientNet) > Vision Transformer (Small ViT)**. With only `11,700` training images (`1,170`/class) at `64×64` and no pretraining, CNN inductive biases (locality + translation equivariance) plus residual skip connections (allowing clean gradient flow across 18 weight layers) should beat both a compact depthwise-separable network (slightly lower capacity) and a scratch ViT (which lacks convolutional inductive bias and tends to overfit or under-converge in `2,730` steps without large-scale pretraining).
  2. **Improvement Over Milestone 1 Best Non-Pretrained (`71.15% VAL / 70.20% TEST`):** Because our M1 Supervised Baseline was a shallow 3-layer strided CNN without skip connections (`2.23M` params, mostly in the `8192 → 256` dense bottleneck), replacing it with an 18-layer `SmallResNet64` (`3×3` stem + 4 residual stages + global average pooling) should lift `VAL` and `TEST` Macro-F1 by roughly **+6 to +12 percentage points** (targeting **~77%–83% `VAL` Macro-F1**), while remaining below the ImageNet-1k pretrained `224×224` ResNet-18 ceiling (`96.80% TEST`).
  3. **Across My 4 ResNet Trials:** `AdamW` with cosine annealing (`lr = 1e-3`, moderate weight decay `1e-2` and light dropout `0.1–0.2`) or `SGD + Nesterov` (`lr = 5e-2`) should achieve the highest `VAL` Macro-F1, whereas too high an `AdamW` learning rate (`3e-3`) may oscillate slightly late in training.
  4. **What Would Change the Prediction:** If the Efficient Network beats ResNet, it would mean depthwise-separable blocks act as stronger structural regularization on 11,700 images; if the scratch ViT beats ResNet, it would mean global self-attention captures full-scene object context better than local `3×3` kernels even without pretraining.
- **Predictions (Moaz — Classifier 2: `SmallEfficientNet64` / MBConv Network):**
  1. **Accuracy vs. Parameter Efficiency (~0.88M vs. ~2.80M Params):** By replacing full `3×3` convolutions with inverted-residual **MBConv** blocks (`1×1` expand + `3×3` depthwise + `1×1` linear project + skip connection, cutting block weights by ~8–22×), `SmallEfficientNet64` uses roughly **3× fewer parameters (~0.88M)** than `SmallResNet64` (`2.80M`). Under the fixed `2,730`-step budget from random initialization, I expect `SmallEfficientNet64` to clearly beat Milestone 1's best scratch baseline (`71.15% VAL / 70.20% TEST`), landing around **76%–83% `VAL` Macro-F1** — competitive with, though likely **1–4 percentage points behind**, `SmallResNet64` (`83.67% VAL F1`) because full `3×3` spatial-channel mixing converges slightly faster in 2,730 steps without extra epochs.
  2. **Across My 4 EfficientNet Trials:** Depthwise separable convolutions have very few weights per channel and rely heavily on `BatchNorm` + `ReLU6`, so **adaptive `AdamW` with a slightly higher learning rate (`lr = 1e-3` to `2e-3`) and mild weight decay (`1e-4` to `1e-3`)** should outperform plain `SGD + Nesterov` (`lr = 0.05`) within `2,730` steps (since depthwise layers historically require longer schedules under SGD).
  3. **What Would Change the Prediction:** If `SmallEfficientNet64` exceeds `83.67% VAL Macro-F1` and beats `SmallResNet64`, it would indicate that its `3×` lower parameter count and linear bottlenecks act as stronger implicit regularization against overfitting on our 11,700 `64×64` training images.
- **Predictions (Youssef — Vision Transformer `SmallViT64`):**
  - **Status:** Committed prior to executing `m2_vit_trial1` through `m2_vit_trial4`
  1. **Expected Ranking & Gap vs. Scratch CNNs (`VAL` Macro-F1):** With `11,700` training images (`1,170`/class) at `64×64` and zero pretraining under a `2,730`-step budget, I expect `SmallViT64` (`8×8` patches → `64` tokens + `[CLS]`, `6` pre-norm encoder layers, `embed_dim = 192`, `3` heads, `~2.72M` params) to **trail** both `SmallResNet64` and `SmallEfficientNet64` by roughly **8–18 percentage points** (targeting **~65%–76% `VAL` Macro-F1**). Unlike CNNs, a pure Vision Transformer has no built-in locality or translation equivariance and must learn spatial structure from scratch via global self-attention and learned positional embeddings, which is data-hungry in low/medium-data regimes.
  2. **Comparison to Milestone 1 Classifiers:** Even without convolutional inductive bias, `SmallViT64` should clearly outperform the M1 frozen encoder probes (`42.5%` linear / `50.9%` MLP `VAL` Macro-F1) and finish competitive with or slightly above the M1 shallow 3-layer supervised CNN baseline (`~71% VAL`), while remaining far below the ImageNet-1k pretrained ResNet-18 ceiling (`96.80% TEST`).
  3. **Across My 4 ViT Trials (`AdamW` + Linear Warmup + Cosine Decay):** Moderate learning rates (`lr = 1e-3` or `5e-4`) with decoupled weight decay (`wd = 0.05`–`0.1`) and dropout (`0.1`–`0.2`) should generalize best, whereas pushing `lr` to `1.5e-3` may converge faster early but overfit or oscillate on `VAL` Macro-F1. Stronger regularization (`wd = 0.1, dropout = 0.2`) should reduce the train–val gap compared to lighter regularization.
  4. **What Would Change the Prediction:** If `SmallViT64` reaches `>82% VAL` Macro-F1 and matches or beats `SmallResNet64`, it would indicate that `8×8` patch tokenization on `64×64` images (only `64` tokens) keeps attention optimization tractable enough for global context to rival local `3×3` convolutions even at `11,700` images.

---

## Study 4: Milestone 2 — Step 2: Five Optimisers on the Best Classifier (Table 2.2)
- **Authors:** Omar *(SGD + Nesterov, AdamW, and Scratch AdamW Verification)* & Moaz *(RMSprop, Adam, NAdam)*
- **Status:** Committed prior to executing the Step 2 optimiser sweep (`5 optimisers × 3 log-spaced learning rates + 2 extra seeds on overall best`)
- **Predictions (Omar):**
  1. **Final Quality (`VAL` Macro-F1):** **AdamW** and **SGD with Nesterov momentum** will finish near the top on `VAL` Macro-F1 (with **AdamW** slightly more consistent across learning rates and **SGD + Nesterov** competitive at its tuned high learning rate `~0.03–0.1`), followed closely by **NAdam** and **Adam**, with **RMSprop** slightly more sensitive to large learning rates.
  2. **Convergence Speed (`steps to 90% of own best VAL accuracy`):** Adaptive optimisers (**NAdam**, **Adam**, **AdamW**) will reach 90% of their best `VAL` accuracy noticeably **faster** (fewer steps, roughly `700–1,300` steps) than **SGD + Nesterov** (roughly `1,400–2,100` steps), demonstrating the trade-off that the fastest optimiser is not always the one that finishes highest.
  3. **Learning-Rate Sensitivity:** `SGD + Nesterov` will require ~30–100× larger learning rates (`0.01–0.1`) than adaptive methods (`1e-4–3e-3`), and all optimisers will degrade noticeably when their learning rate is pushed too high (oscillation/overshoot).
  4. **Scratch `AdamW` Update Rule:** Our manual PyTorch implementation of decoupled weight decay + bias-corrected first/second moments will match `torch.optim.AdamW` step by step within floating-point rounding error (`max |Δw| < 1e-6` over 60 steps).
- **Predictions (Moaz — RMSprop, Adam, and NAdam):**
  1. **Ordering Among My Three Adaptive Optimisers (`VAL` Macro-F1):** I predict **NAdam ≥ Adam > RMSprop** on the winning Step 1 classifier. Both `Adam` and `NAdam` add bias-corrected first-moment momentum on top of `RMSprop`'s squared-gradient scaling (`v_t`), smoothing noisy mini-batch gradients (`batch_size = 128`), while `NAdam`'s Nesterov lookahead step typically edges out `Adam` slightly within a fixed `2,730`-step cosine budget. Because `RMSprop` here runs with library-default `momentum = 0.0`, it lacks first-moment inertia and should trail `Adam`/`NAdam` by **~1–4 percentage points**.
  2. **Best Learning Rate per Family & Sensitivity:** For `Adam` and `NAdam` (`[3e-4, 1e-3, 3e-3]`), **`lr = 1e-3`** should peak while `3e-3` risks early feature-map overshoot (`weight_decay = 0.0` provides no L2 damping, unlike `AdamW`). For `RMSprop` (`[1e-4, 3e-4, 1e-3]`), **`lr = 3e-4` or `1e-3`** should win, with `RMSprop` showing sharper drops if `lr` is too large due to un-bias-corrected early `v_t` estimates.
  3. **Speed (`steps to 90% of own best VAL accuracy`):** **`NAdam`** should be the fastest (or tied with `Adam`/`AdamW`) among all five optimisers to cross 90% of its peak `VAL` accuracy (roughly **`600–1,200` steps**), whereas `AdamW` (`wd = 1e-2`) should reach a slightly higher final `VAL` Macro-F1 than zero-weight-decay `Adam`/`NAdam` thanks to decoupled weight decay regularisation.

---

## Study 5: Milestone 2 — Step 3: New Images from the Chosen Autoencoder (Table 2.3, autoencoder row)
- **Author:** Mohammed
- **Status:** Committed before the final run of `src/m2_generation.py` (chosen Run 3, `d = 256`, no new training; Gaussian fitted to `TRAIN` codes), after development testing of the script.
- **Predictions:**
  1. **`N(0, I)` samples:** the Run 3 codes have per-number means and spreads far from 0 and 1 (Slide 22), so decoding `z ~ N(0, I)` will give near-uniform grey/brown noise with no visible structure. FID against `TRAIN` will be very high (**above 300**).
  2. **Gaussian fitted to `TRAIN` codes (global):** samples will be colourful, blurry blobs (pixel-MSE blur plus a Gaussian that ignores the true shape of the code cloud), not recognisable objects. FID will be clearly lower than the `N(0, I)` FID (a gap of at least **50 points**) but still high (**150–350**).
  3. **Class-conditional samples** (one Gaussian per class; `d = 256` exceeds the ~128 limit for a full covariance with ~1,170 codes per class, so Ledoit–Wolf shrinkage is used): samples will carry colour and background cues only (blue sky for bell cote, green/ochre grass for bustard and magpie, dark/bright scenes for oscilloscope), not object shapes.
  4. **Classifier agreement** (best classifier, requested class): above the 10 % chance level but low, roughly **15–40 %** overall. Best for distinctive-palette classes (`5: bell cote`, `7: oscilloscope`, `9: ice cream`); worst for the two terriers (`2` and `3`), which the classifier will confuse with each other, and for `0: magpie` / `1: bustard`.
  5. **Copy check:** no generated image will be a copy. Pixel RMSE to the nearest `TRAIN` image will stay clearly above 0.05 (expected **0.10–0.25**), since the decoder only produces blurry blends.
  6. **Reconstruction error and time:** `VAL` reconstruction MSE per pixel equals Run 3's `0.007792` (no new training, same checkpoint); the generation step itself takes minutes, not training hours.
  7. **What would change this:** a much higher agreement (>60 %) would mean the class Gaussians carry real object information; an FID gap under 50 points would mean the fitted Gaussian barely helps over `N(0, I)`.

---

## Study 6: Milestone 2 — Step 4: Discriminator / VAE-GAN & Representation Probe (Tables 2.3 & 2.4)
- **Author:** Hazem Khairy
- **Status:** Committed prior to executing `m2_vaegan_fail_nodamp`, `m2_vaegan_stable`, and `m2_table_2_3` / `m2_table_2_4`
- **Setup:** Matching Team T27's Milestone 1 VAE baseline (`latent_dim = 64`, `channels = [32, 64, 128]`, `beta = 1.0`, `kl_warmup_epochs = 5`, `epochs = 30`, `batch_size = 128`, `seed = 42`). Scratch `DCGANDiscriminator` (`64->32->16->8->4`, `~2.76M` params, **no VGG/LPIPS** or any pretrained network in any loss). FID evaluated on **5,000 generated images vs `TRAIN`** via `torchvision` InceptionV3 + `scipy.linalg.sqrtm`.
- **Predictions (Hazem):**
  1. **Unstabilised / Failed Run (`m2_vaegan_fail_nodamp` — no spectral norm, no label smoothing, `lr_d = 1e-3`, `lambda_adv = 1.0`, no feature matching):** I expect the discriminator to overpower the decoder within the first few epochs (`d_loss -> 0`, `P(real|real) -> 1`, `P(real|fake) -> 0`), causing adversarial loss to rise while providing vanishing/uninformative gradients and visibly degraded or noisy reconstructions and samples.
  2. **Stabilised VAE-GAN (`m2_vaegan_stable` — spectral norm, one-sided label smoothing `0.9`, `lr_g = 2e-4`, `lr_d = 1e-4`, `lambda_pixel = 10.0`, `lambda_feat = 1.0`, `lambda_adv = 0.05`):** I expect `P(real)` for real and generated images to remain balanced (closer to `0.5` rather than saturating at `1.0` and `0.0`). Reconstructions should look **sharper / less washed out** than the plain VAE (`ae_vae_bonus`, `VAL MSE = 0.015256`), giving a **lower (better) FID-5000** than the plain VAE, at the cost of a **slightly higher pixel-wise `VAL` MSE** (pixel MSE rewards blurry averages).
  3. **Classifier Agreement & Copy Check:** Because sharper high-frequency textures make objects easier to recognise, class-conditional samples from the stabilised VAE-GAN should achieve comparable or slightly higher Classifier Agreement than plain VAE samples, while nearest-`TRAIN` L2 distances should stay well above zero (no exact copying/memorisation).
  4. **Frozen Encoder Linear Probe (VAE vs VAE-GAN):** Using posterior mean `μ(x)` with zero sampling noise, I expect the frozen VAE-GAN encoder probe to land close to (within roughly `±5` percentage points of) the frozen plain VAE encoder probe — possibly slightly higher if discriminator feature matching retains semantic mid-level structure, or slightly lower if adversarial gradients pull capacity toward local texture realism.
  5. **What Would Change the Prediction:** If the stabilised VAE-GAN yields a *worse* FID-5000 than plain VAE, it would indicate that `lambda_adv` or `lr_d` still caused instability or checkerboard/high-frequency artifacts within the 30-epoch budget on `64×64` ImageNet-10.
---

## Study 7: Milestone 2 — Step 5: Synthetic Usefulness (Table 2.4)
- **Author:** *(Youssef — to be filled before running Step 5)*
- **Predictions:** *(Pending)*
