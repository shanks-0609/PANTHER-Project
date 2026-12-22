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

## Fold 1

The frozen 50-epoch checkpoint was evaluated once on 19 held-out scans. The split fingerprint, held-out scan coverage, case-proxy separation and checkpoint backup passed verification.

| Metric | Fold 1 |
| --- | ---: |
| Mean tumor Dice | 0.43361 |
| Median tumor Dice | 0.43983 |
| Scans with zero tumor overlap | 3/19 |
| Empty tumor masks | 1/19 |
| Mean 5 mm surface Dice | 0.55011 |
| Mean HD95 (mm) | 31.43 |
| Cases with finite distances | 18/19 |
| Mean symmetric surface distance (mm) | 10.45 |
| Tumor volume RMSE (mL) | 52.45 |

Training and final scoring took 23.25 minutes after setup. Final scoring took 40.43 seconds. The GPU peaked at 78.62 °C and 4166 MiB in five-second samples.
