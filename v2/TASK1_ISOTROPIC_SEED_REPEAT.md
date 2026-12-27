# Task 1 independent training seed and probability ensemble

This internal comparison covers 1/5 folds (19 scans). Both models use the same CT initialization, 1 mm spacing, patch, crop, fold, and fixed 25+25-epoch schedule. The second model changes the training seed from 42 to 43. The ensemble averages their class probabilities in the original crop before scoring the native-grid mask. A final arm applies the frozen disjoint-plus-3-mm rescue rule with the archived standalone full-volume transfer donor.

| Candidate | Mean Dice before / after | Dice change [95% interval] | Misses | New misses | Recovered | Matched HD95 before / after (mm) | Finite pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Repeat | 0.63106 / 0.60717 | -0.02389 [-0.07994, +0.01712] | 1 | 1 | 0 | 14.55 / 11.50 | 19/19 |
| Ensemble | 0.63106 / 0.62518 | -0.00588 [-0.04067, +0.01719] | 0 | 0 | 0 | 14.55 / 10.27 | 19/19 |
| Ensemble plus transfer rescue vs ensemble | 0.62518 / 0.63059 | +0.00542 [-0.00629, +0.01666] | 0 | 0 | 0 | 10.27 / 10.12 | 19/19 |

Adding rescue to the ensemble contributes a mean of 0.40 mL of false positives per scan.
