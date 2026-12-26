# Task 1 isotropic continuation

The 1 mm CT-pretrained crop model resumes from epoch 50 with its optimizer and scaler. The restart learning rate is 0.00025. Each fold uses 45 additional epochs and is evaluated on its original held-out scans at epoch 95. Results describe the internal cohort.

| Cohort | Comparator | Mean Dice before / epoch 95 | Dice change [95% interval] | Epoch-95 misses | New misses | Recovered misses | Matched HD95 before / epoch 95 (mm) | Finite pairs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fold 0 | Isotropic epoch 50 | 0.63106 / 0.62902 | -0.00203 [-0.01551, +0.00847] | 0 | 0 | 0 | 14.55 / 10.62 | 19/19 |
| 1/5 completed folds | Isotropic epoch 50 | 0.63106 / 0.62902 | -0.00203 [-0.01551, +0.00847] | 0 | 0 | 0 | 14.55 / 10.62 | 19/19 |
| 1/5 completed folds | Boundary rescue | 0.57319 / 0.62902 | +0.05583 [-0.00374, +0.12049] | 0 | 0 | 0 | 16.67 / 10.62 | 19/19 |
| Tumors below 5 mL | Isotropic epoch 50 | 0.58152 / 0.57553 | -0.00599 [-0.03754, +0.01166] | 0 | 0 | 0 | 11.27 / 11.35 | 7/7 |
| Tumors below 5 mL | Boundary rescue | 0.47241 / 0.57553 | +0.10313 [-0.02118, +0.23744] | 0 | 0 | 0 | 19.31 / 11.35 | 7/7 |
