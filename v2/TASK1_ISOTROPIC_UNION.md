# Task 1 fixed isotropic checkpoint union

Exploratory comparison on 74 held-out scans across 4/5 internal folds. The candidate takes the binary union of the archived epoch-25 and epoch-50 masks on their native MRI grid. The prediction rule uses no reference labels.

| Cohort | Dice before / union | Dice change [95% interval] | Union misses | New misses | Recovered | Matched HD95 before / union (mm) | Finite pairs | Added FP (mL/scan) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All scans | 0.64433 / 0.63884 | -0.00549 [-0.02459, +0.00820] | 2 | 0 | 0 | 12.48 / 14.11 | 74/74 | 0.91 |
| Expansion folds 1–3 | 0.64892 / 0.64265 | -0.00627 [-0.03261, +0.01201] | 2 | 0 | 0 | 11.76 / 13.93 | 55/55 | 1.05 |
