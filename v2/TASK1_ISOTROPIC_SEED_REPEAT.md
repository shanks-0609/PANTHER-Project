# Task 1 independent training seed and probability ensemble

This internal comparison covers 3/5 folds (56 scans). Both models use the same CT initialization, 1 mm spacing, patch, crop, fold, and fixed 25+25-epoch schedule. The second model changes the training seed from 42 to 43. The ensemble averages their class probabilities in the original crop before scoring the native-grid mask. A final arm applies the frozen disjoint-plus-3-mm rescue rule with the archived standalone full-volume transfer donor.

| Candidate | Mean Dice before / after | Dice change [95% interval] | Misses | New misses | Recovered | Matched HD95 before / after (mm) | Finite pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Repeat | 0.67205 / 0.65018 | -0.02188 [-0.05793, +0.00580] | 2 | 2 | 0 | 11.20 / 12.09 | 56/56 |
| Ensemble | 0.67205 / 0.67298 | +0.00093 [-0.01256, +0.01128] | 0 | 0 | 0 | 11.20 / 9.53 | 56/56 |
| Ensemble plus transfer rescue vs ensemble | 0.67298 / 0.67328 | +0.00029 [-0.00989, +0.01035] | 0 | 0 | 0 | 9.53 / 9.55 | 56/56 |

Adding rescue to the ensemble contributes a mean of 0.69 mL of false positives per scan.
