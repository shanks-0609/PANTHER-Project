# Task 1 fixed isotropic checkpoint union

Exploratory comparison on 19 held-out scans across 1/5 internal folds. The candidate takes the binary union of the archived epoch-25 and epoch-50 masks on their native MRI grid. The prediction rule uses no reference labels.

| Cohort | Dice before / union | Dice change [95% interval] | Union misses | New misses | Recovered | Matched HD95 before / union (mm) | Finite pairs | Added FP (mL/scan) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All scans | 0.63106 / 0.62782 | -0.00324 [-0.01122, +0.00367] | 0 | 0 | 0 | 14.55 / 14.66 | 19/19 | 0.51 |
