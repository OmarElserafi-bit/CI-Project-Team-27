| Run | Latent size | VAL recon MSE | Best epoch | Train time (s) | Peak GPU mem (MB) | Parameters | Active units | GPU | Chosen |
|---|---|---|---|---|---|---|---|---|---|
| Run 1: default (d=64) | 64 | 0.014546 | 28 | 59.1 | 202 | 1,243,843 | 64/64 | NVIDIA GeForce RTX 3060 Laptop GPU |  |
| Run 2: latent size 16 | 16 | 0.024530 | 30 | 65.0 | 181 | 457,363 | 16/16 | NVIDIA GeForce RTX 2060 |  |
| Run 3: latent size 256 | 256 | 0.007792 | 22 | 70.4 | 225 | 4,389,763 | 256/256 | NVIDIA GeForce RTX 2060 | <-- chosen |
| Run 4: denoising (noise on input only) | 64 | 0.014593 | 24 | 66.3 | 195 | 1,243,843 | 64/64 | NVIDIA GeForce RTX 2060 |  |
| VAE bonus (mu/logvar + beta*KL) | 64 | 0.015256 | 26 | 63.7 | 196 | 1,768,195 | 64/64 | NVIDIA GeForce RTX 2060 |  |

Fixed error measure: MSE per pixel on VAL (pixels in [0,1]); weights from the best epoch. Chosen: **ae_run3_latent256** (lowest VAL MSE among Runs 1-4). Same epochs/batch/lr/seed in every run.
GPUs used: NVIDIA GeForce RTX 2060, NVIDIA GeForce RTX 3060 Laptop GPU  **(different GPUs: compare training time / memory with care)**
