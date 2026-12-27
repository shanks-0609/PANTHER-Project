# Task 1 isotropic continuation

The 1 mm CT-pretrained crop model resumes from epoch 95 with its optimizer and scaler. The restart learning rate is 0.000125. Each fold uses 25 additional epochs and is evaluated on its original held-out scans at epoch 120. Results describe the internal cohort.

| Cohort | Comparator | Mean Dice before / epoch 120 | Dice change [95% interval] | Epoch-120 misses | New misses | Recovered misses | Matched HD95 before / epoch 120 (mm) | Finite pairs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fold 0 | Isotropic epoch 95 | 0.62902 / 0.62965 | +0.00063 [-0.00553, +0.00916] | 0 | 0 | 0 | 10.62 / 10.65 | 19/19 |
| Fold 1 | Isotropic epoch 95 | 0.68720 / 0.68473 | -0.00247 [-0.00669, +0.00151] | 0 | 0 | 0 | 9.84 / 9.92 | 19/19 |
| 2/2 completed folds | Isotropic epoch 95 | 0.65811 / 0.65719 | -0.00092 [-0.00473, +0.00386] | 0 | 0 | 0 | 10.23 / 10.28 | 38/38 |
| 2/2 completed folds | Boundary rescue | 0.59097 / 0.65719 | +0.06622 [+0.02989, +0.10486] | 0 | 0 | 0 | 16.75 / 10.28 | 38/38 |
| Tumors below 5 mL | Isotropic epoch 95 | 0.63048 / 0.63071 | +0.00022 [-0.00754, +0.01097] | 0 | 0 | 0 | 8.72 / 8.82 | 15/15 |
| Tumors below 5 mL | Boundary rescue | 0.52341 / 0.63071 | +0.10729 [+0.04629, +0.16973] | 0 | 0 | 0 | 19.59 / 8.82 | 15/15 |
