# Task 1 isotropic spacing results

Completed 5/5 frozen internal folds with 92 held-out scans. The 1 mm plan uses a 192 × 128 × 160 mm patch. The earlier plan used about 192 × 114 × 152 mm. The comparison captures the combined spacing and field-of-view change. Fold 0 was used to decide whether to expand. Intervals use 10,000 paired scan-bootstrap draws.

| Cohort | Comparison | Mean Dice before / after | Dice change [95% interval] | Candidate misses | New misses | Recovered misses | Matched HD95 before / after (mm) | Finite pairs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All scans | Anisotropic epoch 50 / isotropic epoch 50 | 0.57563 / 0.63449 | +0.05886 [+0.03093, +0.08892] | 4 | 0 | 2 | 16.61 / 13.07 | 90/92 |
| All scans | Boundary rescue / isotropic epoch 50 | 0.57802 / 0.63449 | +0.05647 [+0.02407, +0.08974] | 4 | 1 | 0 | 23.98 / 13.18 | 91/92 |
| All scans | Continued anisotropic crop / isotropic epoch 50 | 0.59705 / 0.63449 | +0.03744 [+0.01738, +0.05951] | 4 | 0 | 3 | 12.61 / 13.18 | 91/92 |
| All scans | Isotropic epoch 25 / isotropic epoch 50 | 0.62718 / 0.63449 | +0.00731 [-0.00780, +0.02569] | 4 | 0 | 0 | 13.21 / 13.18 | 91/92 |
| Expansion folds 1–4 | Anisotropic epoch 50 / isotropic epoch 50 | 0.57490 / 0.63538 | +0.06048 [+0.02837, +0.09630] | 4 | 0 | 1 | 16.64 / 12.67 | 71/73 |
| Expansion folds 1–4 | Boundary rescue / isotropic epoch 50 | 0.57928 / 0.63538 | +0.05611 [+0.01735, +0.09403] | 4 | 1 | 0 | 25.91 / 12.81 | 72/73 |
| Expansion folds 1–4 | Continued anisotropic crop / isotropic epoch 50 | 0.59797 / 0.63538 | +0.03741 [+0.01484, +0.06276] | 4 | 0 | 2 | 13.21 / 12.81 | 72/73 |
| Expansion folds 1–4 | Isotropic epoch 25 / isotropic epoch 50 | 0.63082 / 0.63538 | +0.00456 [-0.01275, +0.02676] | 4 | 0 | 0 | 13.82 / 12.81 | 72/73 |
| Tumors below 5 mL | Anisotropic epoch 50 / isotropic epoch 50 | 0.50184 / 0.58795 | +0.08611 [+0.03357, +0.14792] | 2 | 0 | 0 | 17.37 / 10.07 | 28/29 |
| Tumors below 5 mL | Boundary rescue / isotropic epoch 50 | 0.47952 / 0.58795 | +0.10843 [+0.05543, +0.16727] | 2 | 0 | 0 | 21.40 / 10.07 | 28/29 |
| Tumors below 5 mL | Continued anisotropic crop / isotropic epoch 50 | 0.53229 / 0.58795 | +0.05566 [+0.02440, +0.09368] | 2 | 0 | 0 | 11.49 / 10.07 | 28/29 |
| Tumors below 5 mL | Isotropic epoch 25 / isotropic epoch 50 | 0.56444 / 0.58795 | +0.02351 [-0.01828, +0.07900] | 2 | 0 | 0 | 15.17 / 10.07 | 28/29 |

The fixed 1 mm recipe improved Dice on the 73 scans in the expansion folds. Across all 92 scans, it recovered two misses versus the matched anisotropic crop model. The existing boundary-rescue reference retains three misses versus four with the 1 mm recipe, so it remains the reference while the continuation is evaluated. Independent validation remains pending.
