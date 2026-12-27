# Task 1 standalone transfer rescue of the 1 mm model

Across 92 frozen internal scans, the 1 mm epoch-50 model missed 4 tumors. 1 of those masks were empty. The archived standalone CT-pretrained full-volume transfer prediction overlapped 1 of the missed tumors. The two predictions jointly missed 3.

The donor is the archived standalone CT-pretrained full-volume transfer output on the same held-out fold. The primary rule adds the donor mask when disjoint and adds donor voxels within 3 mm of the 1 mm prediction when overlapping. Empty-mask fallback and full union are fixed comparators. All rules use predictions alone. False-positive volume counts newly added voxels outside the reference tumor.

| Rule | Mean Dice before / after | Dice change [95% interval] | Misses | New misses | Recovered | Matched HD95 before / after (mm) | Finite pairs | Changed scans | Added FP (mL/scan) | Added FP p95 / max (mL) | Added TP / FP on recovered scans (mL) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Empty-mask fallback | 0.63449 / 0.63449 | +0.00000 [+0.00000, +0.00000] | 4 | 0 | 0 | 13.18 / 13.18 | 91/92 | 1/92 | 0.02 | 0.00 / 1.48 | 0.00 / 0.00 |
| Disjoint rescue + 3 mm extension | 0.63449 / 0.64377 | +0.00928 [-0.00291, +0.02483] | 3 | 0 | 1 | 13.18 / 12.77 | 91/92 | 88/92 | 0.65 | 2.02 / 2.88 | 8.37 / 0.96 |
| Full mask union | 0.63449 / 0.61804 | -0.01645 [-0.04391, +0.00926] | 3 | 0 | 1 | 13.18 / 24.40 | 91/92 | 89/92 | 2.91 | 7.23 / 80.48 | 8.37 / 0.96 |

These data were used for internal model development. The four missed tumors are a retrospective audit subset.

The disjoint plus 3 mm rule recovered one tumor and added 0.96 mL of false positives on that scan. Across the cohort it added a mean of 0.65 mL per scan, compared with 2.91 mL for full union. It also matched the existing boundary-rescue model's three misses while improving mean Dice on these internal folds. The paired Dice interval includes zero. Independent evaluation is pending.
