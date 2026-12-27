# Task 1 boundary-rescue audit of the 1 mm model

Across 92 frozen internal scans, the 1 mm epoch-50 model missed 4 tumors. 1 of those masks were empty. The existing boundary-rescue prediction overlapped 1 of the missed tumors. The two predictions jointly missed 3.

The donor is the existing boundary-rescue output on the same held-out fold. The primary rule adds the donor mask when disjoint and adds donor voxels within 3 mm of the 1 mm prediction when overlapping. Empty-mask fallback and full union are fixed comparators. All rules use predictions alone. False-positive volume counts newly added voxels outside the reference tumor.

| Rule | Mean Dice before / after | Dice change [95% interval] | Misses | New misses | Recovered | Matched HD95 before / after (mm) | Finite pairs | Changed scans | Added FP (mL/scan) | Added FP p95 / max (mL) | Added TP / FP on recovered scans (mL) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Empty-mask fallback | 0.63449 / 0.63449 | +0.00000 [+0.00000, +0.00000] | 4 | 0 | 0 | 13.18 / 13.18 | 91/92 | 1/92 | 0.02 | 0.00 / 1.54 | 0.00 / 0.00 |
| Disjoint rescue + 3 mm extension | 0.63449 / 0.63816 | +0.00367 [-0.01141, +0.02110] | 3 | 0 | 1 | 13.18 / 12.84 | 91/92 | 90/92 | 1.13 | 2.86 / 9.42 | 8.65 / 1.05 |
| Full mask union | 0.63449 / 0.61065 | -0.02384 [-0.05298, +0.00395] | 3 | 0 | 1 | 13.18 / 25.03 | 91/92 | 91/92 | 3.65 | 8.68 / 81.45 | 8.65 / 1.05 |

These data were used for internal model development. The four missed tumors are a retrospective audit subset.

The primary rule recovered one of four missed tumors and introduced no new misses. The recovered tumor was entirely outside the original crop. The standalone transfer donor recovered the same tumor with higher Dice, lower matched HD95, and less added false-positive volume across the cohort. The full union recovered the same tumor and added substantially more false-positive volume. The standalone donor is the stronger internal candidate for follow-up. [Standalone transfer donor comparison](TASK1_ISOTROPIC_TRANSFER_RESCUE.md)
