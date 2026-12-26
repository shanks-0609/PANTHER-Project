# Task 1 fixed isotropic checkpoint union

Exploratory comparison on 92 held-out scans across 5/5 internal folds. The candidate takes the binary union of the archived epoch-25 and epoch-50 masks on their native MRI grid. The prediction rule uses no reference labels.

| Cohort | Dice before / union | Dice change [95% interval] | Union misses | New misses | Recovered | Matched HD95 before / union (mm) | Finite pairs | Added FP (mL/scan) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All scans | 0.63449 / 0.63334 | -0.00115 [-0.01701, +0.01153] | 4 | 0 | 0 | 13.18 / 14.45 | 91/92 | 0.97 |
| Expansion folds 1–4 | 0.63538 / 0.63478 | -0.00060 [-0.02102, +0.01528] | 4 | 0 | 0 | 12.81 / 14.40 | 72/73 | 1.09 |
