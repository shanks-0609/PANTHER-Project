# Gated ResEnc additions

On each of 92 matched held-out scans, keep the current empty-mask fallback and add only voxels already labeled tumor by ResEnc that pass two gates. The gates use tumor-class softmax probability and distance to the standard model's predicted pancreas. The probability rerun reproduced the saved tumor masks on scans where the gates were applied. A missing pancreas supplies no additions. All rules preserve the baseline tumor voxels. Checkpoint backups, fold membership and native grids passed the paired-data checks.

| Rule | Mean Dice | Misses | New misses | Mean HD95 (mm) | Mean 5 mm Surface Dice | Added false-positive volume (mL/scan) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current fallback | 0.48851 | 8/92 | 0 | 25.55 | 0.64013 | 0.00 |
| Full union | 0.49749 | 4/92 | 0 | 54.26 | 0.62327 | 4.13 |
| Probability ≥ 0.80, within 10 mm | 0.51040 | 5/92 | 0 | 32.50 | 0.65344 | 1.34 |
| Probability ≥ 0.80, within 20 mm | 0.51504 | 4/92 | 0 | 34.40 | 0.65551 | 1.57 |
| Probability ≥ 0.90, within 10 mm | 0.50999 | 5/92 | 0 | 32.48 | 0.65546 | 1.08 |
| Probability ≥ 0.90, within 20 mm | 0.51497 | 4/92 | 0 | 33.90 | 0.65836 | 1.26 |

The best qualifying rule used probability ≥ 0.80 and distance ≤ 20 mm. It **met** the combined target of Dice above 0.500, no new misses and lower HD95 than the full union. All 92 scans had finite distances for each rule. Evaluation took 5.57 minutes. The thresholds were compared on internal folds and need independent validation.
