# Task 1 isotropic continuation

The 1 mm CT-pretrained crop model resumes from epoch 50 with its optimizer and scaler. The restart learning rate is 0.00025. Each fold uses 45 additional epochs and is evaluated on its original held-out scans at epoch 95. Results describe the internal cohort.

| Cohort | Comparator | Mean Dice before / epoch 95 | Dice change [95% interval] | Epoch-95 misses | New misses | Recovered misses | Matched HD95 before / epoch 95 (mm) | Finite pairs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fold 0 | Isotropic epoch 50 | 0.63106 / 0.62902 | -0.00203 [-0.01551, +0.00847] | 0 | 0 | 0 | 14.55 / 10.62 | 19/19 |
| Fold 1 | Isotropic epoch 50 | 0.69202 / 0.68720 | -0.00483 [-0.01365, +0.00367] | 0 | 0 | 0 | 9.82 / 9.84 | 19/19 |
| Fold 2 | Isotropic epoch 50 | 0.69425 / 0.69288 | -0.00137 [-0.00818, +0.00635] | 0 | 0 | 0 | 9.12 / 9.40 | 18/18 |
| Fold 3 | Isotropic epoch 50 | 0.55809 / 0.54238 | -0.01572 [-0.03102, -0.00413] | 2 | 0 | 0 | 16.45 / 16.68 | 18/18 |
| 4/5 completed folds | Isotropic epoch 50 | 0.64433 / 0.63842 | -0.00592 [-0.01162, -0.00074] | 2 | 0 | 0 | 12.48 / 11.60 | 74/74 |
| 4/5 completed folds | Boundary rescue | 0.58764 / 0.63842 | +0.05078 [+0.01223, +0.08954] | 2 | 1 | 0 | 23.74 / 11.60 | 74/74 |
| Tumors below 5 mL | Isotropic epoch 50 | 0.60289 / 0.59812 | -0.00477 [-0.01645, +0.00576] | 1 | 0 | 0 | 10.25 / 10.59 | 25/25 |
| Tumors below 5 mL | Boundary rescue | 0.50765 / 0.59812 | +0.09047 [+0.03567, +0.15234] | 1 | 0 | 0 | 21.52 / 10.59 | 25/25 |
