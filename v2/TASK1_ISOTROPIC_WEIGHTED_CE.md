# Task 1 tumor-weighted 1 mm continuation

Completed folds 3, 4 (36 held-out internal scans). The weighted model and original 1 mm model start from the same epoch-25 checkpoint and train 25 more epochs. The weighted arm doubles class-1 cross-entropy weight and keeps the Dice loss unchanged. Folds 3 and 4 contain the remaining misses and were selected retrospectively. Fold 0 provides a comparison on additional held-out scans.

The completed folds cover 3/3 joint misses. Added false positives are relative to the original unrescued 1 mm epoch-50 mask. Recoveries here mean any reference overlap.

| Arm | Mean Dice before / after | Dice change [95% interval] | Misses | New misses | Recovered | Matched HD95 before / after (mm) | Finite pairs | Joint misses recovered | Added FP (mL/scan) | Added FP on recovered joint misses (mL) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weighted tumor cross-entropy | 0.57606 / 0.57181 | -0.00425 [-0.01067, +0.00176] | 5 | 1 | 0 | 16.34 / 16.16 | 35/36 | 0/3 | 0.34 | 0.00 |
| Weighted + fixed transfer rescue | 0.57606 / 0.59312 | +0.01707 [-0.00583, +0.04955] | 3 | 0 | 1 | 16.34 / 15.47 | 35/36 | 0/3 | 0.94 | 0.00 |

Comparing the weighted rescued arm against the existing standalone-transfer rescue on the same scans gives the following paired result.

| Comparison | Mean Dice before / after | Dice change [95% interval] | Misses | New misses | Recovered | Matched HD95 before / after (mm) | Finite pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Existing rescue / weighted rescue | 0.59781 / 0.59312 | -0.00469 [-0.01178, +0.00161] | 3 | 0 | 0 | 17.37 / 17.23 | 36/36 |
