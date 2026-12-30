# Task 1 supervised baseline after 15 epochs

A 3D Attention U-Net trained from scratch on 73 diagnostic MRI scans. It validated on the same 19 scans after every epoch. The best checkpoint was epoch **15**, selected by mean tumor Dice. Reloading it reproduced the recorded score and exported 19 binary tumor masks on their original scan grids.

| Validation metric | One-epoch pilot | Best checkpoint |
| --- | ---: | ---: |
| Mean tumor Dice | 0.00048 | 0.17368 |
| Median tumor Dice | 0.00000 | 0.11938 |
| Zero-overlap scans | 17 | 2 |
| Empty predictions | 0 | 0 |
| Mean 5 mm surface Dice | 0.00227 | 0.21167 |
| Mean symmetric surface distance (mm) | 61.22 | 32.29 |
| Mean HD95 (mm) | 148.40 | 112.84 |
| Cases with finite distances | 19 | 19 |
| Tumor volume RMSE (mL) | 114.61 | 38.90 |

Mean tumor Dice changed by **+0.17320** (+17.32 percentage points). Per-scan Dice improved on 16 scans, declined on 1, and was unchanged on 2.

## Training trend

| Epoch | Training loss | Mean tumor Dice | Zero-overlap scans |
| ---: | ---: | ---: | ---: |
| 1 | 1.4985 | 0.00062 | 16 |
| 2 | 1.1509 | 0.00188 | 15 |
| 3 | 1.1192 | 0.00047 | 17 |
| 4 | 1.0825 | 0.00217 | 12 |
| 5 | 1.0566 | 0.01900 | 3 |
| 6 | 1.0405 | 0.02102 | 3 |
| 7 | 0.9988 | 0.05600 | 5 |
| 8 | 0.9814 | 0.11029 | 6 |
| 9 | 0.9728 | 0.11100 | 5 |
| 10 | 1.0256 | 0.10868 | 6 |
| 11 | 0.9920 | 0.11454 | 4 |
| 12 | 0.9487 | 0.09879 | 4 |
| 13 | 0.9602 | 0.14311 | 7 |
| 14 | 0.9670 | 0.14768 | 6 |
| 15 | 0.9312 | 0.17368 | 2 |

Training and validation took approximately 0.89 hours on a CUDA-enabled RTX 5060 Laptop GPU. PyTorch reserved up to 1096 MiB of CUDA memory for this run. Median inference and native-grid restoration time was 5.26 seconds per validation scan, excluding preprocessing and mask export.

These results use a single development split that also selected the best checkpoint. Generalization to an independent test set remains unmeasured. Distance means include only cases with finite surface distances. Metrics use the same local implementation for both checkpoints.
