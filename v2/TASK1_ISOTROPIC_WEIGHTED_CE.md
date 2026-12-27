# Task 1 tumor-weighted 1 mm continuation

Completed folds 0, 3, 4 (55 held-out internal scans). The weighted model and original 1 mm model start from the same epoch-25 checkpoint and train 25 more epochs. The weighted arm doubles class-1 cross-entropy weight and keeps the Dice loss unchanged. Folds 3 and 4 contain the remaining misses and were selected retrospectively. Fold 0 provides a comparison on additional held-out scans.

The completed folds cover 3/3 joint misses. Added false positives are relative to the original unrescued 1 mm epoch-50 mask. Recoveries here mean any reference overlap.

| Arm | Mean Dice before / after | Dice change [95% interval] | Misses | New misses | Recovered | Matched HD95 before / after (mm) | Finite pairs | Joint misses recovered | Added FP (mL/scan) | Added FP on recovered joint misses (mL) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weighted tumor cross-entropy | 0.59506 / 0.59459 | -0.00047 [-0.00604, +0.00539] | 5 | 1 | 0 | 15.71 / 14.13 | 54/55 | 0/3 | 0.31 | 0.00 |
| Weighted + fixed transfer rescue | 0.59506 / 0.60972 | +0.01467 [-0.00135, +0.03611] | 3 | 0 | 1 | 15.71 / 13.63 | 54/55 | 0/3 | 0.83 | 0.00 |

Comparing the weighted rescued arm against the existing standalone-transfer rescue on the same scans gives the following paired result.

| Comparison | Mean Dice before / after | Dice change [95% interval] | Misses | New misses | Recovered | Matched HD95 before / after (mm) | Finite pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Existing rescue / weighted rescue | 0.61074 / 0.60972 | -0.00102 [-0.00680, +0.00496] | 3 | 0 | 0 | 16.32 / 14.81 | 55/55 |
