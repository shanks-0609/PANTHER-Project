# Task 1 supervised pilot

The first corrected run trained a three-class 3D Attention U-Net for one epoch on 73 diagnostic MRI scans. It used no pretrained weights. Full-volume validation covered all 19 held-out cases on an RTX 5060 Laptop GPU with CUDA. Mean training loss was 1.5039.

| Validation metric | Result |
| --- | ---: |
| Mean tumor Dice | 0.00048 |
| Median tumor Dice | 0.00000 |
| Best case tumor Dice | 0.00798 |
| Cases with zero overlap | 17 of 19 |
| Empty masks | 0 of 19 |
| Mean 5 mm surface Dice | 0.00227 |
| Mean symmetric surface distance | 61.22 mm |
| Mean HD95 | 148.40 mm |
| Tumor volume RMSE | 114.61 mL |

## Checks and interpretation

Reloading the saved checkpoint reproduced the validation Dice exactly. All 19 exported masks were binary and matched the original MRI size, spacing, origin and direction. The reviewed overlays showed false positives far from the annotated tumor, including in bright structures outside the pancreas. Seven automated tests also passed.

The pipeline passed its technical checks. The model showed almost no tumor localization after one epoch. The next experiment restarts the same supervised baseline from scratch for 15 epochs, using the same split and hyperparameters. It logs loss, tumor Dice, zero-overlap counts, time and peak CUDA memory reserved per epoch. We will evaluate the best checkpoint on the same 19 cases to measure progress. This is validation for model development. Independent test performance remains open.
