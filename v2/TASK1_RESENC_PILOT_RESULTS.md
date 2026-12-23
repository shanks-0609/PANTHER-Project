# Residual Encoder nnU-Net pilot

The two full-volume nnU-Net pipelines used 73 training scans and the same 19 held-out fold-0 scans. They trained from scratch for 50 fixed epochs, with full held-out scoring at epoch 50. Both used a 5 GB planning target. The standard planner selected a PlainConvUNet. The ResEnc M planner selected a ResidualEncoderUNet, with a different patch plan. This compares planned pipelines rather than isolating the encoder architecture alone.

| Fold 0 metric | Standard nnU-Net | ResEnc M, 5 GB planning target |
| --- | ---: | ---: |
| Mean tumor Dice | 0.42615 | 0.49606 |
| Median tumor Dice | 0.51413 | 0.57000 |
| Zero-overlap scans | 3/19 | 0/19 |
| Empty tumor masks | 0 | 0 |
| Mean 5 mm Surface Dice | 0.58459 | 0.65130 |
| Mean HD95 on the same 19 scorable scans (mm) | 51.08 | 39.18 |
| Mean symmetric surface distance (mm) | 13.17 | 9.84 |
| Tumor volume RMSE (mL) | 18.84 | 18.99 |
| Patch (z × y × x voxels) | [40, 160, 192] | [40, 128, 192] |
| Training batch size | 2 | 2 |
| Median training time per epoch (s) | 27.01 | 37.90 |
| Training plus final scoring after setup (min) | 24.20 | 33.25 |
| Final scoring time (s) | 41.55 | 66.87 |
| Peak sampled GPU temperature (°C) | 78.50 | 78.88 |
| Peak sampled device memory (MiB) | 4166 | 5020 |

Mean paired Dice rose by **6.99 percentage points**. Dice improved on 11 scans and decreased on 8. The candidate recovered 3 previous misses and introduced 0 new misses. Cutoff-based model selection was not used. The final checkpoint, plans and dataset metadata passed backup hash verification.

These results support testing the same residual-encoder recipe on another frozen fold. The model used more training time and GPU memory, and this one-fold result does not establish an improvement across the 92 scans. The larger volume RMSE and cases where individual Dice regressed remain relevant. Retain the existing default pending replication.

## Fold 1 paired comparison

The two full-volume nnU-Net pipelines used 73 training scans and the same 19 held-out scans on fold 1. They trained from scratch for 50 fixed epochs, with full held-out scoring at epoch 50. Both used a 5 GB planning target. The standard planner selected a PlainConvUNet. The ResEnc M planner selected a ResidualEncoderUNet, with a different patch plan. This compares planned pipelines rather than isolating the encoder architecture alone.

| Fold 1 metric | Standard nnU-Net | ResEnc M, 5 GB planning target |
| --- | ---: | ---: |
| Mean tumor Dice | 0.43361 | 0.44012 |
| Median tumor Dice | 0.43983 | 0.53272 |
| Zero-overlap scans | 3/19 | 1/19 |
| Empty tumor masks | 1 | 0 |
| Mean 5 mm Surface Dice | 0.55011 | 0.55557 |
| Mean HD95 on the same 18 scorable scans (mm) | 31.43 | 56.24 |
| Mean symmetric surface distance (mm) | 10.45 | 25.58 |
| Tumor volume RMSE (mL) | 52.45 | 52.48 |
| Patch (z × y × x voxels) | [40, 160, 192] | [40, 128, 192] |
| Training batch size | 2 | 2 |
| Median training time per epoch (s) | 26.55 | 35.04 |
| Training plus final scoring after setup (min) | 23.25 | 30.95 |
| Final scoring time (s) | 40.43 | 61.43 |
| Peak sampled GPU temperature (°C) | 78.62 | 78.69 |
| Peak sampled device memory (MiB) | 4166 | 5020 |

Mean paired Dice changed by **+0.65 percentage points**. Dice improved on 7 scans and decreased on 11. The candidate recovered 2 previous misses and introduced 0 new misses. Cutoff-based model selection was not used. The final checkpoint, plans and dataset metadata passed backup hash verification.

This is one fixed fold in the internal comparison. Consider Dice, missed scans, boundary distances and runtime together before adopting a configuration.

## Fold 2 paired comparison

The two full-volume nnU-Net pipelines used 74 training scans and the same 18 held-out scans on fold 2. They trained from scratch for 50 fixed epochs, with full held-out scoring at epoch 50. Both used a 5 GB planning target. The standard planner selected a PlainConvUNet. The ResEnc M planner selected a ResidualEncoderUNet, with a different patch plan. This compares planned pipelines rather than isolating the encoder architecture alone.

| Fold 2 metric | Standard nnU-Net | ResEnc M, 5 GB planning target |
| --- | ---: | ---: |
| Mean tumor Dice | 0.58809 | 0.61823 |
| Median tumor Dice | 0.66728 | 0.69612 |
| Zero-overlap scans | 0/18 | 0/18 |
| Empty tumor masks | 0 | 0 |
| Mean 5 mm Surface Dice | 0.73348 | 0.77081 |
| Mean HD95 on the same 18 scorable scans (mm) | 54.04 | 48.43 |
| Mean symmetric surface distance (mm) | 11.35 | 9.01 |
| Tumor volume RMSE (mL) | 22.43 | 25.04 |
| Patch (z × y × x voxels) | [40, 160, 192] | [40, 128, 192] |
| Training batch size | 2 | 2 |
| Median training time per epoch (s) | 27.01 | 35.43 |
| Training plus final scoring after setup (min) | 23.59 | 31.24 |
| Final scoring time (s) | 39.31 | 59.45 |
| Peak sampled GPU temperature (°C) | 78.94 | 79.44 |
| Peak sampled device memory (MiB) | 4166 | 5020 |

Mean paired Dice changed by **+3.01 percentage points**. Dice improved on 9 scans and decreased on 9. The candidate recovered 0 previous misses and introduced 0 new misses. Cutoff-based model selection was not used. The final checkpoint, plans and dataset metadata passed backup hash verification.

This is one fixed fold in the internal comparison. Consider Dice, missed scans, boundary distances and runtime together before adopting a configuration.

## Fold 3 paired comparison

The two full-volume nnU-Net pipelines used 74 training scans and the same 18 held-out scans on fold 3. They trained from scratch for 50 fixed epochs, with full held-out scoring at epoch 50. Both used a 5 GB planning target. The standard planner selected a PlainConvUNet. The ResEnc M planner selected a ResidualEncoderUNet, with a different patch plan. This compares planned pipelines rather than isolating the encoder architecture alone.

| Fold 3 metric | Standard nnU-Net | ResEnc M, 5 GB planning target |
| --- | ---: | ---: |
| Mean tumor Dice | 0.39958 | 0.37587 |
| Median tumor Dice | 0.52504 | 0.37984 |
| Zero-overlap scans | 3/18 | 2/18 |
| Empty tumor masks | 0 | 0 |
| Mean 5 mm Surface Dice | 0.50572 | 0.48899 |
| Mean HD95 on the same 18 scorable scans (mm) | 81.72 | 65.85 |
| Mean symmetric surface distance (mm) | 20.21 | 19.45 |
| Tumor volume RMSE (mL) | 11.99 | 10.70 |
| Patch (z × y × x voxels) | [40, 160, 192] | [40, 128, 192] |
| Training batch size | 2 | 2 |
| Median training time per epoch (s) | 27.00 | 35.64 |
| Training plus final scoring after setup (min) | 23.69 | 31.54 |
| Final scoring time (s) | 43.01 | 62.93 |
| Peak sampled GPU temperature (°C) | 78.81 | 78.47 |
| Peak sampled device memory (MiB) | 4166 | 5020 |

Mean paired Dice changed by **-2.37 percentage points**. Dice improved on 8 scans and decreased on 8. The candidate recovered 1 previous misses and introduced 0 new misses. Cutoff-based model selection was not used. The final checkpoint, plans and dataset metadata passed backup hash verification.

This is one fixed fold in the internal comparison. Consider Dice, missed scans, boundary distances and runtime together before adopting a configuration.

## Fold 4 paired comparison

The two full-volume nnU-Net pipelines used 74 training scans and the same 18 held-out scans on fold 4. They trained from scratch for 50 fixed epochs, with full held-out scoring at epoch 50. Both used a 5 GB planning target. The standard planner selected a PlainConvUNet. The ResEnc M planner selected a ResidualEncoderUNet, with a different patch plan. This compares planned pipelines rather than isolating the encoder architecture alone.

| Fold 4 metric | Standard nnU-Net | ResEnc M, 5 GB planning target |
| --- | ---: | ---: |
| Mean tumor Dice | 0.48093 | 0.49843 |
| Median tumor Dice | 0.57137 | 0.61546 |
| Zero-overlap scans | 3/18 | 3/18 |
| Empty tumor masks | 0 | 2 |
| Mean 5 mm Surface Dice | 0.58853 | 0.60888 |
| Mean HD95 on the same 16 scorable scans (mm) | 47.59 | 42.54 |
| Mean symmetric surface distance (mm) | 15.34 | 10.69 |
| Tumor volume RMSE (mL) | 12.98 | 11.82 |
| Patch (z × y × x voxels) | [40, 160, 192] | [40, 128, 192] |
| Training batch size | 2 | 2 |
| Median training time per epoch (s) | 27.06 | 35.67 |
| Training plus final scoring after setup (min) | 23.73 | 32.03 |
| Final scoring time (s) | 41.52 | 66.66 |
| Peak sampled GPU temperature (°C) | 79.28 | 79.97 |
| Peak sampled device memory (MiB) | 4166 | 5020 |

Mean paired Dice changed by **+1.75 percentage points**. Dice improved on 8 scans and decreased on 7. The candidate recovered 0 previous misses and introduced 0 new misses. Cutoff-based model selection was not used. The final checkpoint, plans and dataset metadata passed backup hash verification.

This is one fixed fold in the internal comparison. Consider Dice, missed scans, boundary distances and runtime together before adopting a configuration.

See the [pooled comparison](TASK1_RESENC_POOLED_RESULTS.md).
