# nnU-Net inference with mirroring

The continuation finished at epoch 67 after 15 epochs without a new best. Its epoch-52 checkpoint reached **0.47302** tumor Dice. This paired inference experiment reused that checkpoint and the same 19 validation scans with no additional training. The only model inference change was enabling nnU-Net's built-in mirroring on the trained axes (0, 1, 2).

| Metric | Standard inference | Mirroring |
| --- | ---: | ---: |
| Mean tumor Dice | 0.47302 | 0.46527 |
| Zero-overlap scans | 2/19 | 3/19 |
| Empty masks | 0 | 0 |
| Mean 5 mm surface Dice | 0.58446 | 0.56857 |
| Mean HD95 (mm) | 53.45 | 49.03 |
| Cases with finite boundary distances | 19 | 19 |
| Time for validation, export and scoring (s) | 45.08 | 273.24 |

Mirroring scored 0.77 percentage points lower, recovered overlap on 0 prior misses and introduced one new miss. Peak PyTorch reserved memory was 1072 MiB. The two original misses both had nonempty masks located away from the reference tumor.

Keep standard inference for the current checkpoint. The selection rule requires higher mean Dice and no increase in zero-overlap cases. This comparison uses the same development split that selected the checkpoint. Performance on independent scans remains unmeasured.

Peak sampled GPU temperature was 75.66 °C. Temperature was sampled every five seconds.
