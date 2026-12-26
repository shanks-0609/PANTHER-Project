# Task 1 empty-crop fallback

The rule uses the full-volume tumor mask if the crop-trained model predicts zero tumor voxels. In all other cases it uses the crop-trained result. It was evaluated on the same 92 audited out-of-fold scans as the [paired comparison](TASK1_CROP_POOLED_RESULTS.md). Saved masks from both models were scored in original scan coordinates. The rule selects exactly one already scored mask per scan, so its metrics can be recomputed directly from the selected per-scan records. Split fingerprints, native grids, exact paired case coverage and checkpoint backups passed verification.

| Metric | Full-volume | Crop-trained | Empty-crop fallback |
| --- | ---: | ---: | ---: |
| Mean tumor Dice | 0.46489 | 0.48468 | 0.48851 |
| Median tumor Dice | 0.57767 | 0.51232 | 0.51232 |
| Zero-overlap scans | 12/92 | 10/92 | 8/92 |
| Empty tumor masks | 1/92 | 3/92 | 0/92 |
| Mean 5 mm Surface Dice | 0.59194 | 0.63358 | 0.64013 |
| Mean HD95 (mm) | 52.94 | 25.07 | 25.55 |
| Finite boundary distances | 91/92 | 89/92 | 92/92 |
| Mean HD95 on the same 88 finite scans (mm) | 53.39 | 25.28 | 25.28 |
| Tumor volume RMSE (mL) | 28.30 | 28.27 | 28.26 |

The rule switched **3 of 92 scans**, recovered **2** crop misses and introduced **0** new misses relative to crop alone. Mean Dice improved by **0.38 percentage points** and fell short of 0.50000. The rule leaves nonempty masks in place, including masks with no tumor overlap.

The crop pipeline already requires the full-volume prediction to locate the pancreas. The fallback selects between those existing masks and requires no additional model pass. This is a retrospective comparison on the same internal folds. Independent performance remains unmeasured.
