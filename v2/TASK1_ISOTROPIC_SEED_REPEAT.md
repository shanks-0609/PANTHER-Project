# Task 1 independent training seed and probability ensemble

This internal comparison covers 4/5 folds (74 scans). Both models use the same CT initialization, 1 mm spacing, patch, crop, fold, and fixed 25+25-epoch schedule. The second model changes the training seed from 42 to 43. The ensemble averages their class probabilities in the original crop before scoring the native-grid mask. A final arm applies the frozen disjoint-plus-3-mm rescue rule with the archived standalone full-volume transfer donor.

| Candidate | Mean Dice before / after | Dice change [95% interval] | Misses | New misses | Recovered | Matched HD95 before / after (mm) | Finite pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Repeat | 0.64433 / 0.62298 | -0.02136 [-0.05060, +0.00274] | 4 | 2 | 0 | 12.48 / 13.45 | 74/74 |
| Ensemble | 0.64433 / 0.64350 | -0.00084 [-0.01235, +0.00924] | 2 | 0 | 0 | 12.48 / 11.42 | 74/74 |
| Ensemble plus transfer rescue vs ensemble | 0.64350 / 0.65368 | +0.01018 [-0.00372, +0.02873] | 1 | 0 | 1 | 11.42 / 11.13 | 74/74 |

Adding rescue to the ensemble contributes a mean of 0.60 mL of false positives per scan.
