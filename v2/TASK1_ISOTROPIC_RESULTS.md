# Task 1 isotropic spacing results

Completed 4/5 frozen internal folds with 74 held-out scans. The 1 mm plan uses a 192 × 128 × 160 mm patch. The earlier plan used about 192 × 114 × 152 mm. The comparison captures the combined spacing and field-of-view change. Fold 0 was used to decide whether to expand. Intervals use 10,000 paired scan-bootstrap draws.

| Cohort | Comparison | Mean Dice before / after | Dice change [95% interval] | Candidate misses | New misses | Recovered misses | Matched HD95 before / after (mm) | Finite pairs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All scans | Anisotropic epoch 50 / isotropic epoch 50 | 0.57050 / 0.64433 | +0.07384 [+0.04130, +0.10883] | 2 | 0 | 2 | 15.83 / 12.34 | 73/74 |
| All scans | Boundary rescue / isotropic epoch 50 | 0.58764 / 0.64433 | +0.05669 [+0.01931, +0.09497] | 2 | 1 | 0 | 23.74 / 12.48 | 74/74 |
| All scans | Continued anisotropic crop / isotropic epoch 50 | 0.59808 / 0.64433 | +0.04625 [+0.02380, +0.07074] | 2 | 0 | 3 | 12.24 / 12.48 | 74/74 |
| All scans | Isotropic epoch 25 / isotropic epoch 50 | 0.63002 / 0.64433 | +0.01431 [-0.00242, +0.03557] | 2 | 0 | 0 | 13.24 / 12.48 | 74/74 |
| Expansion folds 1–3 | Anisotropic epoch 50 / isotropic epoch 50 | 0.56776 / 0.64892 | +0.08116 [+0.04109, +0.12553] | 2 | 0 | 1 | 15.58 / 11.56 | 54/55 |
| Expansion folds 1–3 | Boundary rescue / isotropic epoch 50 | 0.59263 / 0.64892 | +0.05629 [+0.00821, +0.10205] | 2 | 1 | 0 | 26.18 / 11.76 | 55/55 |
| Expansion folds 1–3 | Continued anisotropic crop / isotropic epoch 50 | 0.59966 / 0.64892 | +0.04926 [+0.02268, +0.08081] | 2 | 0 | 2 | 12.89 / 11.76 | 55/55 |
| Expansion folds 1–3 | Isotropic epoch 25 / isotropic epoch 50 | 0.63583 / 0.64892 | +0.01309 [-0.00700, +0.04165] | 2 | 0 | 0 | 14.05 / 11.76 | 55/55 |
| Tumors below 5 mL | Anisotropic epoch 50 / isotropic epoch 50 | 0.50307 / 0.60289 | +0.09982 [+0.04169, +0.16734] | 1 | 0 | 0 | 15.11 / 10.25 | 25/25 |
| Tumors below 5 mL | Boundary rescue / isotropic epoch 50 | 0.50765 / 0.60289 | +0.09524 [+0.04224, +0.15690] | 1 | 0 | 0 | 21.52 / 10.25 | 25/25 |
| Tumors below 5 mL | Continued anisotropic crop / isotropic epoch 50 | 0.54105 / 0.60289 | +0.06184 [+0.03147, +0.10053] | 1 | 0 | 0 | 11.77 / 10.25 | 25/25 |
| Tumors below 5 mL | Isotropic epoch 25 / isotropic epoch 50 | 0.56773 / 0.60289 | +0.03516 [-0.00913, +0.09682] | 1 | 0 | 0 | 15.97 / 10.25 | 25/25 |
