# Task 1 isotropic continuation

The 1 mm CT-pretrained crop model resumes from epoch 50 with its optimizer and scaler. The restart learning rate is 0.00025. Each fold uses 45 additional epochs and is evaluated on its original held-out scans at epoch 95. Results describe the internal cohort.

| Cohort | Comparator | Mean Dice before / epoch 95 | Dice change [95% interval] | Epoch-95 misses | New misses | Recovered misses | Matched HD95 before / epoch 95 (mm) | Finite pairs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fold 0 | Isotropic epoch 50 | 0.63106 / 0.62902 | -0.00203 [-0.01551, +0.00847] | 0 | 0 | 0 | 14.55 / 10.62 | 19/19 |
| Fold 1 | Isotropic epoch 50 | 0.69202 / 0.68720 | -0.00483 [-0.01365, +0.00367] | 0 | 0 | 0 | 9.82 / 9.84 | 19/19 |
| Fold 2 | Isotropic epoch 50 | 0.69425 / 0.69288 | -0.00137 [-0.00818, +0.00635] | 0 | 0 | 0 | 9.12 / 9.40 | 18/18 |
| Fold 3 | Isotropic epoch 50 | 0.55809 / 0.54238 | -0.01572 [-0.03102, -0.00413] | 2 | 0 | 0 | 16.45 / 16.68 | 18/18 |
| Fold 4 | Isotropic epoch 50 | 0.59403 / 0.59772 | +0.00370 [-0.01179, +0.01895] | 3 | 1 | 0 | 16.22 / 17.26 | 17/18 |
| 5/5 completed folds | Isotropic epoch 50 | 0.63449 / 0.63045 | -0.00404 [-0.00963, +0.00114] | 5 | 1 | 0 | 13.18 / 12.65 | 91/92 |
| 5/5 completed folds | Boundary rescue | 0.57802 / 0.63045 | +0.05243 [+0.01966, +0.08623] | 5 | 2 | 0 | 23.98 / 12.65 | 91/92 |
| Tumors below 5 mL | Isotropic epoch 50 | 0.58795 / 0.58273 | -0.00523 [-0.01710, +0.00579] | 2 | 0 | 0 | 10.07 / 10.25 | 28/29 |
| Tumors below 5 mL | Boundary rescue | 0.47952 / 0.58273 | +0.10320 [+0.05035, +0.16082] | 2 | 0 | 0 | 21.40 / 10.25 | 28/29 |

Across all five folds, epoch 50 retained higher mean Dice and had one fewer miss. Epoch 95 lowered matched HD95 by 0.53 mm on 91 scans. The fixed epoch-120 extension on folds 0 and 1 yielded no further mean Dice gain. [Epoch-120 results](TASK1_ISOTROPIC_EPOCH120.md)
