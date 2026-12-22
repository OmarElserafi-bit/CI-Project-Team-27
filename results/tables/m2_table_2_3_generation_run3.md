| Generator | VAL Recon MSE `[0,1]` | FID-5000 vs `TRAIN` | Agreement (M1 C3) | Agreement (M1 ResNet-18) | Train Time (s) | Kept Params |
|---|---:|---:|---:|---:|---:|---:|
| Chosen AE (M1 ae_run3_latent256, d=256) | 0.007792 | 230.859 | 30.30% | 13.14% | 70.371 | 4,389,763 |
| AE-GAN (Scratch dcgan, m2_aegan_run3_d256, d=256) | 0.012278 | 255.156 | 33.70% | 16.72% | 2259.545 | 4,389,763 |
