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

## Fold 2

The frozen 50-epoch checkpoint was evaluated once on 18 held-out scans. The split fingerprint, held-out scan coverage, case-proxy separation and checkpoint backup passed verification.

| Metric | Fold 2 |
| --- | ---: |
| Mean tumor Dice | 0.58809 |
| Median tumor Dice | 0.66728 |
| Scans with zero tumor overlap | 0/18 |
| Empty tumor masks | 0/18 |
| Mean 5 mm surface Dice | 0.73348 |
| Mean HD95 (mm) | 54.04 |
| Cases with finite distances | 18/18 |
| Mean symmetric surface distance (mm) | 11.35 |
| Tumor volume RMSE (mL) | 22.43 |

Training and final scoring took 23.59 minutes after setup. Final scoring took 39.31 seconds. The GPU peaked at 78.94 °C and 4166 MiB in five-second samples.

## Fold 3

The frozen 50-epoch checkpoint was evaluated once on 18 held-out scans. The split fingerprint, held-out scan coverage, case-proxy separation and checkpoint backup passed verification.

| Metric | Fold 3 |
| --- | ---: |
| Mean tumor Dice | 0.39958 |
| Median tumor Dice | 0.52504 |
| Scans with zero tumor overlap | 3/18 |
| Empty tumor masks | 0/18 |
| Mean 5 mm surface Dice | 0.50572 |
| Mean HD95 (mm) | 81.72 |
| Cases with finite distances | 18/18 |
| Mean symmetric surface distance (mm) | 20.21 |
| Tumor volume RMSE (mL) | 11.99 |

Training and final scoring took 23.69 minutes after setup. Final scoring took 43.01 seconds. The GPU peaked at 78.81 °C and 4166 MiB in five-second samples.

## Fold 4

The frozen 50-epoch checkpoint was evaluated once on 18 held-out scans. The split fingerprint, held-out scan coverage, case-proxy separation and checkpoint backup passed verification.

| Metric | Fold 4 |
| --- | ---: |
| Mean tumor Dice | 0.48093 |
| Median tumor Dice | 0.57137 |
| Scans with zero tumor overlap | 3/18 |
| Empty tumor masks | 0/18 |
| Mean 5 mm surface Dice | 0.58853 |
| Mean HD95 (mm) | 46.51 |
| Cases with finite distances | 18/18 |
| Mean symmetric surface distance (mm) | 15.34 |
| Tumor volume RMSE (mL) | 12.98 |

Training and final scoring took 23.73 minutes after setup. Final scoring took 41.52 seconds. The GPU peaked at 79.28 °C and 4166 MiB in five-second samples.
