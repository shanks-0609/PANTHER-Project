# Task 1 isotropic continuation

The 1 mm CT-pretrained crop model resumes from epoch 50 with its optimizer and scaler. The restart learning rate is 0.00025. Each fold uses 45 additional epochs and is evaluated on its original held-out scans at epoch 95. Results describe the internal cohort.

| Cohort | Comparator | Mean Dice before / epoch 95 | Dice change [95% interval] | Epoch-95 misses | New misses | Recovered misses | Matched HD95 before / epoch 95 (mm) | Finite pairs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fold 0 | Isotropic epoch 50 | 0.63106 / 0.62902 | -0.00203 [-0.01551, +0.00847] | 0 | 0 | 0 | 14.55 / 10.62 | 19/19 |
| Fold 1 | Isotropic epoch 50 | 0.69202 / 0.68720 | -0.00483 [-0.01365, +0.00367] | 0 | 0 | 0 | 9.82 / 9.84 | 19/19 |
| Fold 2 | Isotropic epoch 50 | 0.69425 / 0.69288 | -0.00137 [-0.00818, +0.00635] | 0 | 0 | 0 | 9.12 / 9.40 | 18/18 |
| 3/5 completed folds | Isotropic epoch 50 | 0.67205 / 0.66929 | -0.00277 [-0.00862, +0.00252] | 0 | 0 | 0 | 11.20 / 9.96 | 56/56 |
| 3/5 completed folds | Boundary rescue | 0.60984 / 0.66929 | +0.05944 [+0.02367, +0.09586] | 0 | 0 | 0 | 24.45 / 9.96 | 56/56 |
| Tumors below 5 mL | Isotropic epoch 50 | 0.62899 / 0.62475 | -0.00424 [-0.02021, +0.00968] | 0 | 0 | 0 | 8.42 / 8.54 | 18/18 |
| Tumors below 5 mL | Boundary rescue | 0.53805 / 0.62475 | +0.08670 [+0.02786, +0.15062] | 0 | 0 | 0 | 17.43 / 8.54 | 18/18 |
