# Task 1 anatomy-constrained soft-focus test

The base model averages seed-42 and seed-43 probabilities and applies the fixed standalone-transfer rescue. The candidate adds at most one component from the ensemble tumor probability map. Eligible voxels have tumor probability at least 0.25, lie within 10 mm of the predicted pancreas, and are outside the base mask. The component with the greatest probability mass must occupy at least 0.25 mL. These settings were used in earlier PANTHER soft-focus research and were fixed for this replay.

Across 92 held-out scans, the new rule recovered 0 additional cases from the original subset of 3 joint misses. Added false-positive volume across the cohort averaged 0.25 mL per scan (95th percentile 1.64, 6.31 maximum). Added false positives on the recovered joint misses totaled 0.00 mL.

The 95th-percentile ensemble tumor probabilities within the available reference crops for the joint misses ranged from 0.0000 to 0.0001. These reference scores were used only to diagnose the missed tumors after scoring.

| Arm | Mean Dice before / after | Dice change [95% interval] | Misses | New misses | Recovered | Matched HD95 before / after (mm) | Finite pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed soft focus | 0.64434 / 0.64065 | -0.00369 [-0.00792, +0.00008] | 3 | 0 | 0 | 12.91 / 14.99 | 92/92 |
