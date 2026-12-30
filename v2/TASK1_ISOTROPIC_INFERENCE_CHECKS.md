# Task 1 crop coverage and inference checks

Replayed the frozen 1 mm epoch-50 checkpoint on 92 internal scans. Among 4 original misses, one reference tumor was fully outside the original crop and three were fully inside. The wider crop retained 38.8% of the tumor volume for each fully excluded miss.

The wider crop adds 20 mm of padding in each direction to the saved crop. The full-MRI arm runs the same crop-trained checkpoint over the native scan. The mirroring arm uses the checkpoint's trained axes and the original crop. These comparisons are exploratory. Added false positives are newly predicted voxels outside the reference tumor and exclude voxels already predicted by the baseline.

| Arm | Mean Dice before / after | Dice change [95% interval] | Misses | New misses | Recovered | Matched HD95 before / after (mm) | Finite pairs | Added FP (mL/scan) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Crop extended by 20 mm | 0.63449 / 0.64713 | +0.01264 [-0.01031, +0.03726] | 4 | 0 | 0 | 13.18 / 14.55 | 91/92 | 2.60 |
| Full MRI | 0.63449 / 0.41479 | -0.21970 [-0.27243, -0.16576] | 3 | 0 | 1 | 13.18 / 141.28 | 91/92 | 34.10 |
| Original crop with mirroring | 0.63449 / 0.64729 | +0.01280 [+0.00516, +0.02180] | 5 | 1 | 0 | 12.65 / 11.81 | 90/92 | 0.33 |

None of the three inference changes recovered any of the three misses shared by both donor candidates. Full-MRI inference recovered only the same fourth tumor already recovered by each donor and added substantially more false-positive volume. Mirroring improved mean Dice and matched HD95, with one new miss. [Remaining-misses audit](TASK1_ISOTROPIC_REMAINING_MISSES.md)
