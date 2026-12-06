# CSE473 Computational Intelligence (Fall 2026) — Team T27

**Autoencoder & Generative Representations on a 10-Class ILSVRC-2012 Subset**  
**Team Members:** Omar · Mohammed · Moaz · Hazem · Youssef  
**Assigned Classes (Team T27):** `0: magpie` · `1: bustard` · `2: silky terrier` · `3: soft-coated wheaten terrier` · `4: bee` · `5: bell cote` · `6: flute` · `7: oscilloscope` · `8: soccer ball` · `9: ice cream`

---

## Dataset Setup

All 10 Team T27 classes are stored in a single pre-processed archive `data/imagenet10_64x64.npz` (**166.0 MB**) available on the [Team T27 Google Drive](https://drive.google.com/drive/folders/1bIduFGOnEjwRDfdVUgmXjpDjmaidgx77), paired with deterministic split index files committed in `data/splits/`.

- **Do not download the full ILSVRC-2012 archive (~170 GB).** Load the compact `data/imagenet10_64x64.npz` archive directly.
- **ImageNet Terms of Access:** Each team member must accept the ImageNet terms of access (via [image-net.org](https://www.image-net.org/), Kaggle, or Hugging Face) before using the dataset.
- **Reproducibility:** The archive can be reproduced deterministically from raw ILSVRC-2012 files using [notebooks/kaggle_build_dataset.ipynb](notebooks/kaggle_build_dataset.ipynb) or [src/dataset.py](src/dataset.py).

After downloading from Drive, place the following gitignored file locally (never commit the `.npz` archive):
1. `data/imagenet10_64x64.npz` (`166.0 MB`) — preprocessed 10-class dataset.

Best-epoch autoencoder checkpoints (`checkpoints/*_best.pt`, 2–18 MB each) are committed to the repository (SHA-256 logged in `results/checkpoints.csv`); `*_last.pt` resume files stay local and gitignored.

---

## Data, Model & Training Specification

### 1. Dataset Archive (`data/imagenet10_64x64.npz`)
Use `NPZImageDataset(Path("data/imagenet10_64x64.npz"), split="train" | "val" | "test" | "train_10pct")` from `src/utils.py`, or access the NumPy arrays directly:

| Key | Shape | Dtype | Description |
| :--- | :--- | :--- | :--- |
| `X_train` | `(11700, 64, 64, 3)` | `uint8` | `0..255` HWC RGB (`1,170` per class). Normalize by `/ 255.0` and permute to `(3, 64, 64)` `float32` in `[0, 1]`. |
| `y_train` | `(11700,)` | `int64` | Class labels `0..9` matching `configs/assignment_card.json`. |
| `X_val` | `(1300, 64, 64, 3)` | `uint8` | Stratified 10% validation split (`130` per class) used for all model selection and visualizations. |
| `y_val` | `(1300,)` | `int64` | Class labels `0..9`. |
| `X_test` | `(500, 64, 64, 3)` | `uint8` | Official ILSVRC-2012 validation images (`50` per class). Held out strictly for final evaluation. |
| `y_test` | `(500,)` | `int64` | Class labels `0..9`. |
| `train_10pct_idx` | `(1170,)` | `int64` | Fixed-seed (`seed=42`) stratified 10% subset indices into `X_train` (`117` per class) for label-efficiency experiments. |
| `class_names` | `(10,)` | `str` | Human-readable class names (`0..9`). |
| `wnids` | `(10,)` | `str` | ImageNet WordNet IDs (`n01582220` .. `n07614500`). |

Preprocessing: non-RGB images (`163` grayscale `L` images; `0` rejected files) converted to 3-channel RGB, center-cropped to the largest centered square, and resized to `64 × 64` via Bicubic interpolation. Split files and channel statistics are stored in `data/splits/`.

### 2. Convolutional Autoencoder Architecture (`src/autoencoder.py`)
All Milestone 1 autoencoder runs share the scratch `ConvAutoencoder` implementation in `src/autoencoder.py`:

- **Encoder (`ConvEncoder`):** 3× `(Conv2d k=3, stride=2, pad=1 → BatchNorm2d → ReLU)` with channels `3 → 32 → 64 → 128` (`64×64 → 32×32 → 16×16 → 8×8`), `Flatten(8192)`, `Linear(8192, latent_dim)` (plus parallel `fc_logvar` when `is_vae=True`).
- **Decoder (`ConvDecoder`):** `Linear(latent_dim, 8192)`, `Unflatten(128, 8, 8)`, 2× `(ConvTranspose2d k=3, stride=2, pad=1, output_padding=1 → BatchNorm2d → ReLU)` (`128 → 64 → 32`), final `ConvTranspose2d(32 → 3)` + `Sigmoid()` mapping outputs into `[0, 1]`.
- **Parameters (`latent_dim = 64`):** `1,243,843`.
- **API:** `model.encode(x)` returns `(mu, logvar)`; `model.decode(z)` returns reconstructed `[0, 1]` images `(B, 3, 64, 64)`.
- **Checkpoint schema (`checkpoints/<run_id>_best.pt`):** `model_state_dict`, `config`, `epoch`, `best_val_mse`, `optimizer_state_dict`, `history`.

### 3. Shared Training Configuration (Milestone 1 Runs 1–4)
All autoencoder runs use the same per-pixel MSE reconstruction metric over `[0, 1]` and training budget for controlled comparison:

| Setting | Value | Details |
| :--- | :--- | :--- |
| `epochs` | `30` | All runs use identical training schedule (`batch_size = 128`, `lr = 1e-3`, `Adam`, `seed = 42`, `loss_metric = "mse"`). |
| Run 1 — Default *(Omar)* | `latent_dim = 64`, `denoising = False`, `is_vae = False` | `VAL MSE = 0.014546` (Epoch 28), `64/64` active units. |
| Run 2 — Smaller Latent *(Mohammed)* | `latent_dim = 16`, `denoising = False`, `is_vae = False` | `VAL MSE = 0.024530` (Epoch 30), `16/16` active units. |
| **Run 3 — Larger Latent *(Mohammed, Chosen)*** | **`latent_dim = 256`**, `denoising = False`, `is_vae = False` | **Lowest `VAL MSE = 0.007792`** (Epoch 22), `256/256` active units — chosen encoder for Steps 3 & 4. |
| Run 4 — Denoising *(Mohammed)* | `latent_dim = 64`, `denoising = True`, `noise_sigma = 0.1` | `VAL MSE = 0.014593` (Epoch 24), `64/64` active units; Gaussian noise on inputs only, clean target loss. |
| Optional VAE Study *(Mohammed)* | `latent_dim = 64`, `is_vae = True`, `beta = 1.0` | `VAL MSE = 0.015256` (Epoch 26), `64/64` active units; per-pixel KL normalization (`kl / 12288`), `kl_warmup_epochs = 5`. |

---

## Repository Layout

```text
.
├── configs/
│   ├── assignment_card.json         # Team T27 class mapping and preprocessing specification
│   ├── ae_run1_default.json         # Run 1 Default autoencoder configuration (d=64)
│   ├── ae_run2_latent16.json        # Run 2 Smaller latent configuration (d=16)
│   ├── ae_run3_latent256.json       # Run 3 Larger latent configuration (d=256, chosen)
│   ├── ae_run4_denoising.json       # Run 4 Denoising autoencoder configuration (d=64, sigma=0.1)
│   └── ae_vae_bonus.json            # Optional VAE study configuration (d=64, beta=1.0)
├── data/
│   ├── splits/                      # Deterministic TRAIN / VAL / TEST / 10%-TRAIN split indices & stats
│   └── imagenet10_64x64.npz         # Compact 166 MB dataset archive (gitignored; hosted on Drive)
├── notebooks/
│   └── kaggle_build_dataset.ipynb   # Reproducible Kaggle dataset extraction notebook
├── src/
│   ├── utils.py                     # Seeding, hardware profiling, run logging, SHA-256 registry, NPZImageDataset
│   ├── dataset.py                   # Dataset preprocessing, balance verification, Table 1.1 & Figure 1
│   ├── autoencoder.py               # Scratch ConvAutoencoder, training/resume loop, Figures 2 & 3
│   ├── compare_runs_fig2.py         # Combined reconstruction error curves across Runs 1–4 & VAE
│   ├── make_table_1_2.py            # Table 1.2 summary builder across autoencoder runs
│   ├── latent_map.py                # VAL t-SNE/UMAP projections and k-NN class overlap analysis (Figure 4A)
│   └── latent_traversal_interp.py   # Latent dimension traversals (Figure 4B) and interpolations (Figure 4C)
├── results/
│   ├── predictions.md               # Pre-study hypotheses logged prior to experimental runs
│   ├── checkpoints.csv              # Checkpoint SHA-256 hashes and URLs
│   ├── runs/                        # Structured JSON logs per training run
│   ├── tables/                      # Summary CSV/JSON/MD tables (Table 1.1, Table 1.2, latent overlap stats)
│   └── figures/                     # Report figures (Figures 1, 2, 3, 4A, 4A-Overlap, 4B, 4C)
├── tests/
│   ├── test_milestone1_pipeline.py  # Automated end-to-end Milestone 1 verification tests
│   └── test_mohammed_scripts.py     # Unit tests for Table 1.2 and latent traversal/interpolation scripts
└── requirements.txt
```

---

## Usage

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Train an Autoencoder Run
```bash
python -m src.autoencoder --config configs/ae_run1_default.json --npz data/imagenet10_64x64.npz
```

### Generate 2D Latent Maps (t-SNE & UMAP) and Overlap Analysis (Chosen Run 3 Encoder)
```bash
python -m src.latent_map --checkpoint checkpoints/ae_run3_latent256_best.pt --npz data/imagenet10_64x64.npz
```

### Run Automated Verification Tests
```bash
pytest -v
```
