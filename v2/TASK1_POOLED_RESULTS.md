# Pooled Task 1 grouped evaluation

The standard 3D nnU-Net ran from scratch for 50 fixed epochs in each of five case-proxy folds. Preprocessing and planning used the training portion of each fold. Each held-out scan was scored once, using the fixed epoch-50 checkpoint. The pooled set covers all 92 audited scans exactly once. All five checkpoint backups matched by SHA-256.

| Fold | Scans | Mean Dice | Median Dice | Zero overlap | Empty | 5 mm Surface Dice | Mean HD95 (mm) | Finite distances | Train + score (min) | Peak sampled GPU (°C) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 19 | 0.42615 | 0.51413 | 3 | 0 | 0.58459 | 51.08 | 19 | 24.20 | 78.50 |
| 1 | 19 | 0.43361 | 0.43983 | 3 | 1 | 0.55011 | 31.43 | 18 | 23.25 | 78.62 |
| 2 | 18 | 0.58809 | 0.66728 | 0 | 0 | 0.73348 | 54.04 | 18 | 23.59 | 78.94 |
| 3 | 18 | 0.39958 | 0.52504 | 3 | 0 | 0.50572 | 81.72 | 18 | 23.69 | 78.81 |
| 4 | 18 | 0.48093 | 0.57137 | 3 | 0 | 0.58853 | 46.51 | 18 | 23.73 | 79.28 |
| **Pooled** | **92** | **0.46489** | **0.57767** | **12** | **1** | **0.59194** | **52.94** | **91** | 118.45 total | 79.28 max |

Pooled Dice was computed over the 92 per-scan values. A descriptive bootstrap of these fixed out-of-fold scores gave a 95% interval of **0.405–0.523**. It does not account for training variation or shared training data among folds. The median reference tumor volume was **3.90 mL** on zero-overlap scans and **9.39 mL** on scans with overlap. Among the 11 zero-overlap scans that still had a nonempty prediction, the median distance from the closest predicted tumor voxel to the reference tumor was **22.96 mm**.

Boundary means exclude empty surfaces and are accompanied by the finite-case count. Peak sampled device memory was 4166 MiB. Times exclude planning and preprocessing setup.

This is fixed-budget internal cross-validation. Earlier experiments on the same dataset informed the recipe. Its pooled result uses a different evaluation design from the **0.47302** development checkpoint, which remains preserved. Neither result estimates performance on an independent test set.

The predominant observable failure on zero-overlap scans is a nonempty mask placed away from the tumor. Another short continuation or a postprocessing filter cannot directly add overlap where the model predicts none. A separately validated localization or transfer-learning experiment is a better next comparison. The [PANTHER winning implementation](https://github.com/MIC-DKFZ/panther) provides a reference for transfer learning, though its external pretraining data and ensemble differ from this project's setup.

## Exploratory localization audit

Using the largest predicted pancreas component plus a fixed 20 mm margin in each direction, the resulting region contained at least 95% of the reference tumor in 87 of 92 scans, including all 12 zero-overlap cases. It fully contained the reference tumor in 83 of 92 scans and covered a median of 7.51% of the MRI voxel grid. This audit uses existing out-of-fold masks and annotations to measure crop coverage. It does not measure the accuracy of a model operating within that crop. The cases with incomplete coverage argue against making a hard crop the default without a suitable fallback.
