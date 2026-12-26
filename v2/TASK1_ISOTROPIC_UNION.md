# Task 1 fixed isotropic checkpoint union

Exploratory comparison on 38 held-out scans across 2/5 internal folds. The candidate takes the binary union of the archived epoch-25 and epoch-50 masks on their native MRI grid. The prediction rule uses no reference labels.

| Cohort | Dice before / union | Dice change [95% interval] | Union misses | New misses | Recovered | Matched HD95 before / union (mm) | Finite pairs | Added FP (mL/scan) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All scans | 0.66154 / 0.64427 | -0.01727 [-0.05128, +0.00324] | 0 | 0 | 0 | 12.18 / 15.28 | 38/38 | 0.99 |
| Expansion fold 1 | 0.69202 / 0.66072 | -0.03131 [-0.09523, +0.00809] | 0 | 0 | 0 | 9.82 / 15.90 | 19/19 | 1.46 |
