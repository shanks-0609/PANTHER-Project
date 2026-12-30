# Small-tumor training continuation

Each crop-trained fold resumed from its frozen epoch-50 model, optimizer and scaler. Cases with native reference tumor volumes at or below the training fold median received twice the usual case-sampling weight. Those volumes came only from that fold's training labels. The original data augmentation and foreground-patch rule were retained. Each model ran six extra epochs with a polynomial learning rate starting at 0.001. The final epoch was evaluated once on the original held-out scans. All 92 case pairs, native output grids, split fingerprints and original checkpoint backups were verified.

| Metric | Original additive rule | Continuation with empty fallback | Continuation with same additive rule |
| --- | ---: | ---: | ---: |
| Mean tumor Dice | 0.50069 | 0.47704 | 0.49261 |
| Median tumor Dice | 0.56528 | 0.51912 | 0.54228 |
| Zero-overlap scans | 6/92 | 9/92 | 6/92 |
| New misses versus original additive rule | 0 | 3 | 0 |
| New misses versus original empty-only fallback | 0 | 2 | 0 |
| Original joint misses recovered | 0 | 0 | 0 |
| Empty masks | 0 | 0 | 0 |
| Mean 5 mm Surface Dice | 0.64497 | 0.63153 | 0.64185 |
| Mean HD95 (mm) | 32.66 | 23.55 | 31.66 |
| Scans with finite distances | 92/92 | 92/92 | 92/92 |
| Mean HD95 on the same 92 finite scans (mm) | 32.66 | 23.55 | 31.66 |
| Volume RMSE (mL) | 28.27 | 28.31 | 28.29 |

The additive rule in both columns is fixed at the previous 0.90 confidence gate and 0.25 soft-focus probability cutoff. Neither fixed continuation met all three Dice, miss and matched HD95 criteria. The five joint misses were assessed after training, with their labels excluded from the corresponding fold's training and sampling decisions.

The five continuations took 11.83 minutes in total, including final fold scoring after initialization. Peak sampled GPU temperature was 77.53°C and peak sampled device memory was 3338 MiB. All five continuation checkpoints and their plans were copied and checked by SHA-256. The original checkpoints were preserved.

This is a paired internal comparison. Repeating another six epochs at the same restart rate without case weighting would be necessary to isolate the effect of the sampling change. The evaluation does not establish independent performance.
