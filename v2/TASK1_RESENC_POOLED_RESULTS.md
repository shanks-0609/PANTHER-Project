# Pooled Task 1 Residual Encoder comparison

Both models trained from scratch for 50 fixed epochs on each of the five frozen patient-proxy folds, using training-only planning and native-grid validation once per fold at epoch 50. The paired set covers 92 distinct scans. Fold manifests, case separation, both model families' checkpoint backups and their saved plans were verified. The residual encoder uses the ResEnc M planner with a 5 GB target and a different patch configuration from standard nnU-Net.

| Pooled metric | Standard nnU-Net | ResEnc M |
| --- | ---: | ---: |
| Mean tumor Dice | 0.46489 | 0.48536 |
| Median tumor Dice | 0.57767 | 0.57691 |
| Missed tumors with zero overlap | 12/92 | 6/92 |
| Empty predictions | 1 | 2 |
| Mean 5 mm Surface Dice | 0.59194 | 0.61486 |
| Mean HD95 (mm) | 52.94 | 53.10 |
| Scans with finite distances | 91/92 | 90/92 |
| Mean HD95 on the same 89 scorable scans (mm) | 53.28 | 50.50 |
| Volume RMSE (mL) | 28.30 | 28.56 |
| Total training and final scoring after setup (min) | 118.45 | 159.01 |
| Total final scoring and mask export (s) | 205.83 | 317.34 |
| Peak sampled temperature (°C) | 79.28 | 79.97 |
| Peak sampled device memory (MiB) | 4166 | 5020 |

Mean paired Dice changed by **+2.05 percentage points**. Dice improved on 43 scans, declined on 43 and was unchanged on 6. ResEnc recovered **6** previously missed scans and introduced **0** new misses. The descriptive 95% paired bootstrap interval was **-0.80 to +5.30 percentage points**. It conditions on these trained folds and does not measure retraining or independent-cohort uncertainty.

Keep the existing empty-mask fallback as the research demo default. This experiment compares two full-volume models. The crop-trained and fallback results are available separately on the same development dataset. ResEnc is a candidate for independent testing alongside the current configuration, with the different resource and error tradeoffs documented. See [the individual ResEnc fold reports](TASK1_RESENC_PILOT_RESULTS.md).
