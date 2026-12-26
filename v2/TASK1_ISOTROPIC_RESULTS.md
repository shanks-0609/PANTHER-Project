# Task 1 isotropic spacing results

Completed 2/5 frozen internal folds with 38 held-out scans. The 1 mm plan uses a 192 × 128 × 160 mm patch. The earlier plan used about 192 × 114 × 152 mm. The comparison captures the combined spacing and field-of-view change. Fold 0 was used to decide whether to expand. Intervals use 10,000 paired scan-bootstrap draws.

| Cohort | Comparison | Mean Dice before / after | Dice change [95% interval] | Candidate misses | New misses | Recovered misses | Matched HD95 before / after (mm) | Finite pairs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All scans | Anisotropic epoch 50 / isotropic epoch 50 | 0.58696 / 0.66154 | +0.07458 [+0.03024, +0.12536] | 0 | 0 | 1 | 17.69 / 12.18 | 38/38 |
| All scans | Boundary rescue / isotropic epoch 50 | 0.59097 / 0.66154 | +0.07057 [+0.03523, +0.10804] | 0 | 0 | 0 | 16.75 / 12.18 | 38/38 |
| All scans | Continued anisotropic crop / isotropic epoch 50 | 0.61609 / 0.66154 | +0.04545 [+0.01565, +0.07980] | 0 | 0 | 1 | 10.84 / 12.18 | 38/38 |
| All scans | Isotropic epoch 25 / isotropic epoch 50 | 0.63361 / 0.66154 | +0.02793 [+0.00195, +0.06669] | 0 | 0 | 0 | 13.41 / 12.18 | 38/38 |
| Expansion fold 1 | Anisotropic epoch 50 / isotropic epoch 50 | 0.59549 / 0.69202 | +0.09653 [+0.02109, +0.18170] | 0 | 0 | 0 | 18.85 / 9.82 | 19/19 |
| Expansion fold 1 | Boundary rescue / isotropic epoch 50 | 0.60874 / 0.69202 | +0.08328 [+0.03992, +0.12525] | 0 | 0 | 0 | 16.82 / 9.82 | 19/19 |
| Expansion fold 1 | Continued anisotropic crop / isotropic epoch 50 | 0.63865 / 0.69202 | +0.05337 [+0.01243, +0.10488] | 0 | 0 | 0 | 11.33 / 9.82 | 19/19 |
| Expansion fold 1 | Isotropic epoch 25 / isotropic epoch 50 | 0.65402 / 0.69202 | +0.03800 [-0.00390, +0.10710] | 0 | 0 | 0 | 15.92 / 9.82 | 19/19 |
| Tumors below 5 mL | Anisotropic epoch 50 / isotropic epoch 50 | 0.54337 / 0.63650 | +0.09313 [+0.02380, +0.18106] | 0 | 0 | 0 | 14.18 / 8.62 | 15/15 |
| Tumors below 5 mL | Boundary rescue / isotropic epoch 50 | 0.52341 / 0.63650 | +0.11308 [+0.05295, +0.17452] | 0 | 0 | 0 | 19.59 / 8.62 | 15/15 |
| Tumors below 5 mL | Continued anisotropic crop / isotropic epoch 50 | 0.56018 / 0.63650 | +0.07631 [+0.02871, +0.13688] | 0 | 0 | 0 | 8.95 / 8.62 | 15/15 |
| Tumors below 5 mL | Isotropic epoch 25 / isotropic epoch 50 | 0.56685 / 0.63650 | +0.06964 [+0.00875, +0.16328] | 0 | 0 | 0 | 16.78 / 8.62 | 15/15 |
