# nnU-Net and Attention U-Net after 25 epochs

nnU-Net trained from scratch with a 25-epoch learning-rate schedule and the same 73 training scans and 19 full validation scans as the earlier experiments. Each nnU-Net epoch used 73 optimizer updates at batch size 2. Attention U-Net used 73 updates at batch size 1. The held-out split fingerprint and case identities matched. Both nnU-Net runs used training scans only for planning and selected their best epoch by mean tumor Dice on the same development split.

| Run | Best epoch | Best mean tumor Dice | Zero-overlap scans at best epoch | Median train (s) | Median validation (s) | Median total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Attention U-Net, 25 epochs | 25 | 0.19834 | 4/19 | 48.13 | 107.53 | 154.66 |
| nnU-Net, 15 epochs | 15 | 0.15837 | 6/19 | 27.07 | 41.59 | 68.60 |
| nnU-Net, 25 epochs | 23 | 0.39761 | 4/19 | 27.06 | 41.34 | 68.35 |

The 25-epoch nnU-Net changed mean Dice by **+19.93 percentage points** relative to the 25-epoch Attention U-Net and **+23.92 points** relative to the 15-epoch nnU-Net. Highest mean Dice on this split: **nnU-Net**. The first nnU-Net epoch with any tumor overlap in the 25-epoch run was 15. The best checkpoint had 0 empty tumor predictions.

The experiment took 28.82 minutes after setup. Peak sampled GPU temperature was 84.78°C, peak sampled device memory was 4348 MiB, and PyTorch peak training memory reserved was 4228 MiB. Cooling pauses totaled 0 seconds. Five-second samples can miss brief peaks. The best nnU-Net checkpoint was backed up and hash-verified.

Validation timings reflect different pipelines. nnU-Net timing includes native mask export. Both models used the same tumor Dice metric, while their patch sizes, spacing, batch sizes and optimizers differed. A single development split was used for model selection and evaluation.

| nnU-Net epoch | Mean tumor Dice | Empty predictions | Zero-overlap scans | Train + validation (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.00000 | 19 | 19 | 64.47 |
| 2 | 0.00000 | 19 | 19 | 67.16 |
| 3 | 0.00000 | 19 | 19 | 68.57 |
| 4 | 0.00000 | 19 | 19 | 68.12 |
| 5 | 0.00000 | 19 | 19 | 68.18 |
| 6 | 0.00000 | 19 | 19 | 68.22 |
| 7 | 0.00000 | 19 | 19 | 68.32 |
| 8 | 0.00000 | 19 | 19 | 67.90 |
| 9 | 0.00000 | 19 | 19 | 67.53 |
| 10 | 0.00000 | 19 | 19 | 68.18 |
| 11 | 0.00000 | 19 | 19 | 67.90 |
| 12 | 0.00000 | 19 | 19 | 68.04 |
| 13 | 0.00000 | 19 | 19 | 68.11 |
| 14 | 0.00000 | 19 | 19 | 68.47 |
| 15 | 0.00473 | 12 | 14 | 68.35 |
| 16 | 0.22326 | 0 | 4 | 68.42 |
| 17 | 0.27193 | 0 | 3 | 68.80 |
| 18 | 0.34818 | 0 | 2 | 68.78 |
| 19 | 0.37527 | 0 | 3 | 68.78 |
| 20 | 0.30756 | 0 | 2 | 68.88 |
| 21 | 0.30268 | 0 | 4 | 69.15 |
| 22 | 0.37203 | 0 | 3 | 68.52 |
| 23 | 0.39761 | 0 | 4 | 68.51 |
| 24 | 0.37706 | 0 | 4 | 68.59 |
| 25 | 0.38680 | 0 | 4 | 68.66 |
