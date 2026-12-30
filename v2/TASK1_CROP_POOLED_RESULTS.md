# Pooled Task 1 crop-training comparison

Both nnU-Net pipelines used 50 fixed training epochs per fold with training-only planning. Each of 92 audited scans appeared once out of fold in each pipeline. Crop training used training reference pancreas boxes. Held-out crop placement used predictions from the corresponding frozen full-volume model. Segmentations were scored on the original MRI grids. Case sets, split fingerprints, ten fold checkpoint backups and the original development checkpoint backup passed verification.

| Pooled metric across 92 scans | Full-volume nnU-Net | Crop-trained nnU-Net |
| --- | ---: | ---: |
| Mean tumor Dice | 0.46489 | 0.48468 |
| Median tumor Dice | 0.57767 | 0.51232 |
| Zero-overlap scans | 12/92 | 10/92 |
| Empty tumor masks | 1/92 | 3/92 |
| Mean 5 mm Surface Dice | 0.59194 | 0.63358 |
| Mean HD95 (mm) | 52.94 | 25.07 |
| Scans with finite distances | 91/92 | 89/92 |
| Mean HD95 on the same 88 finite-distance scans (mm) | 53.39 | 25.28 |
| Tumor volume RMSE (mL) | 28.30 | 28.27 |
| Training plus final scored pass after setup (min) | 118.45 | 91.95 |
| Final scoring and mask export for all scans (s) | 205.83 | 19.29 added after the full-volume pass |
| Peak sampled GPU temperature (°C) | 79.28 | 80.00 |
| Peak sampled GPU device memory (MiB) | 4166 | 3313 |

Crop training changed mean paired Dice by **+1.98 percentage points**. Dice rose on 50 scans, fell on 37, and was tied on 5. It recovered **7** previous misses and introduced **5** new ones. A descriptive paired bootstrap on these fixed out-of-fold predictions gave a 95% interval of **-2.19 to +5.96 percentage points** for the mean change. The interval does not account for shared training sets or training variation across new model fits.

The crop pipeline needs a full-volume localization pass. Adding the measured full-volume scored pass and the crop scored pass gives approximately **225.12 seconds** over all 92 scans, with separate scoring and export in both measurements. This is a sum of measured phases, not a fresh end-to-end latency benchmark.

This comparison is internal, and the dataset helped inform the model design. The original 0.47302 development score is based on a different 19-scan comparison and remains backed up. More discussion and individual fold tradeoffs are in [the paired fold reports](TASK1_CROP_RESULTS.md).

The crop pipeline is a promising boundary-refinement candidate. The observed mean Dice improvement is modest, the paired interval includes zero, and median Dice and empty-mask counts favor full-volume inference. Keep full-volume inference as the current research default and retain the crop pipeline for independent paired validation.
