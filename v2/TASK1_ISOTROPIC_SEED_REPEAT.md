# Task 1 independent training seed and probability ensemble

This internal comparison covers 5/5 folds (92 scans). Both models use the same CT initialization, 1 mm spacing, patch, crop, fold, and fixed 25+25-epoch schedule. The second model changes the training seed from 42 to 43. The ensemble averages their class probabilities in the original crop before scoring the native-grid mask. A final arm applies the frozen disjoint-plus-3-mm rescue rule with the archived standalone full-volume transfer donor.

| Candidate | Mean Dice before / after | Dice change [95% interval] | Misses | New misses | Recovered | Matched HD95 before / after (mm) | Finite pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Repeat | 0.63449 / 0.61910 | -0.01539 [-0.04006, +0.00548] | 7 | 3 | 0 | 13.18 / 13.93 | 91/92 |
| Ensemble | 0.63449 / 0.63594 | +0.00145 [-0.00886, +0.01138] | 5 | 1 | 0 | 13.18 / 12.63 | 91/92 |
| Ensemble plus transfer rescue vs ensemble | 0.63594 / 0.64434 | +0.00841 [-0.00380, +0.02414] | 3 | 0 | 2 | 12.94 / 12.91 | 92/92 |

Adding rescue to the ensemble contributes a mean of 0.70 mL of false positives per scan.
