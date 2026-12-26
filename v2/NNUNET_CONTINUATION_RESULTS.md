# nnU-Net continuation from epoch 23

The continuation restored model weights, the SGD optimizer and CUDA scaler from the best epoch-23 checkpoint. The first additional epoch was 24. It started at learning rate 0.001483 and used a new polynomial decay to a cap of 100 total epochs. The run could stop from epoch 50 onward after achieving 0.50 mean Dice or going 15 epochs without a new best score.

The same 73 training and 19 validation scans were used. Validation continued at full scan resolution with native-grid tumor-only Dice. This run ended after epoch **67**. Stop reason: **no improvement for 15 epochs**.

| Checkpoint | Epoch | Mean tumor Dice | Scans with zero overlap |
| --- | ---: | ---: | ---: |
| Previous nnU-Net best | 23 | 0.39761 | 4/19 |
| Best checkpoint after continuation | 52 | **0.47302** | 2/19 |

Mean Dice changed by **+7.54 percentage points**. Median training plus validation time was **69.96 seconds** per additional epoch. Total continuation time after setup was **52.4 minutes**. The GPU peaked at **79.16°C** and **4310 MiB** of device memory in five-second samples.

The best checkpoint and its plans were copied and verified by SHA-256. This validation split was used to select the best checkpoint and make stopping decisions.

| Epoch | Tumor Dice | Zero-overlap scans | Train + validation (s) |
| ---: | ---: | ---: | ---: |
| 24 | 0.28045 | 4 | 65.36 |
| 25 | 0.38744 | 4 | 67.80 |
| 26 | 0.40339 | 2 | 69.03 |
| 27 | 0.35026 | 4 | 68.86 |
| 28 | 0.40091 | 2 | 70.78 |
| 29 | 0.41063 | 4 | 69.89 |
| 30 | 0.33533 | 5 | 71.70 |
| 31 | 0.40977 | 3 | 72.54 |
| 32 | 0.42930 | 2 | 69.76 |
| 33 | 0.42285 | 2 | 69.53 |
| 34 | 0.42412 | 3 | 69.24 |
| 35 | 0.39731 | 3 | 69.51 |
| 36 | 0.43377 | 3 | 69.61 |
| 37 | 0.42269 | 4 | 69.46 |
| 38 | 0.38789 | 3 | 69.27 |
| 39 | 0.41304 | 3 | 68.81 |
| 40 | 0.42577 | 4 | 69.43 |
| 41 | 0.41603 | 4 | 69.13 |
| 42 | 0.44530 | 3 | 69.55 |
| 43 | 0.39724 | 1 | 69.74 |
| 44 | 0.45561 | 3 | 69.45 |
| 45 | 0.43838 | 4 | 69.79 |
| 46 | 0.43483 | 4 | 69.50 |
| 47 | 0.44665 | 3 | 70.04 |
| 48 | 0.45975 | 2 | 69.78 |
| 49 | 0.45245 | 3 | 69.60 |
| 50 | 0.44844 | 2 | 71.24 |
| 51 | 0.37879 | 1 | 72.96 |
| 52 | 0.47302 | 2 | 72.85 |
| 53 | 0.46531 | 3 | 72.21 |
| 54 | 0.46872 | 1 | 72.06 |
| 55 | 0.34257 | 4 | 71.03 |
| 56 | 0.41870 | 2 | 70.67 |
| 57 | 0.46424 | 2 | 71.75 |
| 58 | 0.38101 | 4 | 71.29 |
| 59 | 0.40372 | 1 | 71.94 |
| 60 | 0.41014 | 3 | 71.63 |
| 61 | 0.43958 | 4 | 71.11 |
| 62 | 0.42791 | 4 | 71.94 |
| 63 | 0.42526 | 4 | 71.77 |
| 64 | 0.41026 | 3 | 71.27 |
| 65 | 0.45803 | 3 | 71.27 |
| 66 | 0.46508 | 3 | 71.07 |
| 67 | 0.43633 | 3 | 71.31 |
