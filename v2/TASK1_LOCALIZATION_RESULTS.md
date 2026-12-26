# Task 1 localization continuation

Completed folds 0, 1, 2, 3, 4. Arms started from the same fold-specific crop-transfer weights and optimizer. The control uses random patches. The intervention chooses tumor-centered patches with probability 0.5 and random patches otherwise. A training-only loss plateau may stop a run before its cap. The original outer folds are scored once per candidate. The 5 mL analysis is descriptive.

Rescue preserves the incumbent mask and adds predicted crop tumor components of at least 10 voxels when they do not overlap it. Paired HD95 uses scans with finite distance for the specific model and the incumbent. Relative comparisons are internal.

| Scope | Arm | Dice | Misses | New misses vs incumbent | Recovered vs incumbent | Matched HD95 incumbent / arm (mm) | Matched scans | Added FP (mL/scan) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All completed scans | Current boundary rescue | 0.57802 | 3/92 | 0 | 0 | 24.53 / 24.53 | 92 | — |
| All completed scans | Epoch-50 crop | 0.57563 | 6/92 | 3 | 0 | 24.15 / 17.29 | 91 | — |
| All completed scans | Continued crop control | 0.59705 | 7/92 | 4 | 0 | 24.53 / 13.10 | 92 | — |
| All completed scans | Tumor-centered crop | 0.57629 | 7/92 | 4 | 0 | 24.76 / 16.25 | 91 | — |
| All completed scans | Incumbent + control proposals | 0.57691 | 3/92 | 0 | 0 | 24.53 / 25.11 | 92 | 0.14 |
| All completed scans | Incumbent + tumor-centered proposals | 0.57547 | 3/92 | 0 | 0 | 24.53 / 26.63 | 92 | 0.24 |
| Tumors below 5 mL | Current boundary rescue | 0.47952 | 2/29 | 0 | 0 | 23.24 / 23.24 | 29 | — |
| Tumors below 5 mL | Epoch-50 crop | 0.50184 | 2/29 | 0 | 0 | 23.24 / 19.45 | 29 | — |
| Tumors below 5 mL | Continued crop control | 0.53229 | 2/29 | 0 | 0 | 23.24 / 13.06 | 29 | — |
| Tumors below 5 mL | Tumor-centered crop | 0.48894 | 3/29 | 1 | 0 | 23.94 / 16.99 | 28 | — |
| Tumors below 5 mL | Incumbent + control proposals | 0.47929 | 2/29 | 0 | 0 | 23.24 / 24.07 | 29 | 0.16 |
| Tumors below 5 mL | Incumbent + tumor-centered proposals | 0.47952 | 2/29 | 0 | 0 | 23.24 / 23.27 | 29 | 0.33 |

## Training checks

| Fold | Arm | Extra epochs | Forced patches | Patches containing tumor after augmentation | Stop |
| --- | --- | ---: | ---: | ---: | --- |
| 0 | control | 24 | 0.0% | 99.9% | epoch cap |
| 0 | tumor_centered | 24 | 49.4% | 99.9% | epoch cap |
| 1 | control | 24 | 0.0% | 99.7% | epoch cap |
| 1 | tumor_centered | 24 | 51.4% | 99.8% | epoch cap |
| 2 | control | 24 | 0.0% | 99.4% | epoch cap |
| 2 | tumor_centered | 24 | 49.4% | 99.7% | epoch cap |
| 3 | control | 24 | 0.0% | 99.4% | epoch cap |
| 3 | tumor_centered | 24 | 49.9% | 99.8% | epoch cap |
| 4 | control | 24 | 0.0% | 99.5% | epoch cap |
| 4 | tumor_centered | 24 | 49.2% | 99.8% | epoch cap |

## Decision

Retain the current boundary rescue. The random-patch continuation improved overlap and boundary error, but each standalone continuation missed seven tumors. Tumor-centered sampling had lower mean Dice than the matched random-patch control, including on tumors below 5 mL. Adding disjoint proposals from either arm recovered zero misses. The targeted rescue added 0.24 mL of false-positive volume per scan and increased matched HD95 from 24.53 mm to 26.63 mm.

Across all 92 scans, the centered-minus-random Dice difference was -0.02077, with a paired 95% scan-bootstrap interval of -0.04384 to -0.00131. In the 29 scans with tumors below 5 mL, the difference was -0.04335, with an interval of -0.10946 to +0.01111. These are internal results.
