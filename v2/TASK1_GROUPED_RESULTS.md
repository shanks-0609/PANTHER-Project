# Task 1 patient-grouped evaluation

## Fold 0

The standard 3D nnU-Net trained from scratch on 73 scans for 50 fixed epochs. The 19 held-out scans remained outside planning and training and were scored once, after epoch 50. Scan identities matched the frozen fold and the case-proxy groups did not overlap. The checkpoint and its plans were copied and hash-verified.

| Metric | Fold 0 |
| --- | ---: |
| Mean tumor Dice | 0.42615 |
| Median tumor Dice | 0.51413 |
| Scans with zero tumor overlap | 3/19 |
| Empty tumor masks | 0/19 |
| Mean 5 mm surface Dice | 0.58459 |
| Mean HD95 (mm) | 51.08 |
| Mean symmetric surface distance (mm) | 13.17 |
| Tumor volume RMSE (mL) | 18.84 |

Training and final scoring took 24.2 minutes after setup. Final scoring took 41.55 seconds. Peak sampled temperature was 78.5 °C and device memory reached 4166 MiB. This fold uses a different split from the original 19-scan development experiment. Compare candidates on identical folds and report the pooled 92-scan result only after all five are complete.
