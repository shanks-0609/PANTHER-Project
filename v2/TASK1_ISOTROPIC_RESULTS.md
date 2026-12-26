# Task 1 isotropic spacing results

Completed 1/5 frozen internal folds with 19 held-out scans. The 1 mm plan uses a 192 × 128 × 160 mm patch. The earlier plan used about 192 × 114 × 152 mm. The comparison captures the combined spacing and field-of-view change. Fold 0 was used to decide whether to expand. Intervals use 10,000 paired scan-bootstrap draws.

| Cohort | Comparison | Mean Dice before / after | Dice change [95% interval] | Candidate misses | New misses | Recovered misses | Matched HD95 before / after (mm) | Finite pairs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All scans | Anisotropic epoch 50 / isotropic epoch 50 | 0.57843 / 0.63106 | +0.05263 [+0.01066, +0.10310] | 0 | 0 | 1 | 16.54 / 14.55 | 19/19 |
| All scans | Boundary rescue / isotropic epoch 50 | 0.57319 / 0.63106 | +0.05787 [+0.00309, +0.11725] | 0 | 0 | 0 | 16.67 / 14.55 | 19/19 |
| All scans | Continued anisotropic crop / isotropic epoch 50 | 0.59352 / 0.63106 | +0.03754 [-0.00380, +0.08126] | 0 | 0 | 1 | 10.36 / 14.55 | 19/19 |
| All scans | Isotropic epoch 25 / isotropic epoch 50 | 0.61319 / 0.63106 | +0.01786 [-0.00297, +0.04789] | 0 | 0 | 0 | 10.89 / 14.55 | 19/19 |
| Tumors below 5 mL | Anisotropic epoch 50 / isotropic epoch 50 | 0.53574 / 0.58152 | +0.04578 [+0.02604, +0.06286] | 0 | 0 | 0 | 10.10 / 11.27 | 7/7 |
| Tumors below 5 mL | Boundary rescue / isotropic epoch 50 | 0.47241 / 0.58152 | +0.10911 [+0.00141, +0.23000] | 0 | 0 | 0 | 19.31 / 11.27 | 7/7 |
| Tumors below 5 mL | Continued anisotropic crop / isotropic epoch 50 | 0.51530 / 0.58152 | +0.06622 [+0.01536, +0.13092] | 0 | 0 | 0 | 10.07 / 11.27 | 7/7 |
| Tumors below 5 mL | Isotropic epoch 25 / isotropic epoch 50 | 0.53804 / 0.58152 | +0.04348 [-0.00132, +0.11596] | 0 | 0 | 0 | 11.68 / 11.27 | 7/7 |
