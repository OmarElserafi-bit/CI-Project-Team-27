| Generator | VAL Recon MSE `[0,1]` | FID-5000 vs `TRAIN` | Agreement (M1 C3) | Agreement (M1 ResNet-18) | Train Time (s) | Kept Params |
|---|---:|---:|---:|---:|---:|---:|
| Plain VAE (M1 ae_vae_bonus, d=64) | 0.015256 | 220.572 | 28.12% | 16.82% | 63.715 | 1,768,195 |
| VAE-GAN (Scratch dcgan, m2_vaegan_stable, d=64) | 0.021772 | 226.953 | 30.16% | 17.16% | 2209.924 | 1,768,195 |
