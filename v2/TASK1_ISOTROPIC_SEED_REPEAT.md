# Task 1 independent training seed and probability ensemble

This internal comparison covers 2/5 folds (38 scans). Both models use the same CT initialization, 1 mm spacing, patch, crop, fold, and fixed 25+25-epoch schedule. The second model changes the training seed from 42 to 43. The ensemble averages their class probabilities in the original crop before scoring the native-grid mask. A final arm applies the frozen disjoint-plus-3-mm rescue rule with the archived standalone full-volume transfer donor.

| Candidate | Mean Dice before / after | Dice change [95% interval] | Misses | New misses | Recovered | Matched HD95 before / after (mm) | Finite pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Repeat | 0.66154 / 0.63961 | -0.02193 [-0.05173, +0.00210] | 1 | 1 | 0 | 12.18 / 12.55 | 38/38 |
| Ensemble | 0.66154 / 0.65598 | -0.00556 [-0.02380, +0.00771] | 0 | 0 | 0 | 12.18 / 10.05 | 38/38 |
| Ensemble plus transfer rescue vs ensemble | 0.65598 / 0.65883 | +0.00286 [-0.00726, +0.01257] | 0 | 0 | 0 | 10.05 / 9.97 | 38/38 |

Adding rescue to the ensemble contributes a mean of 0.47 mL of false positives per scan.
