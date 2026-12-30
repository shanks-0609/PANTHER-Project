# ResEnc reuse on the same 92 scans

This retrospective comparison reuses native-grid out-of-fold masks and checks both split provenance and model backups. The ResEnc fallback tries ResEnc when the crop is empty and retains the standard full-volume fallback if ResEnc is also empty. The union adds all ResEnc tumor voxels to the current empty-mask fallback.

| Rule | Mean tumor Dice | Zero-overlap scans | New misses vs. default | Empty masks | Mean 5 mm Surface Dice | Mean HD95 (mm) | Finite distances | Original joint misses recovered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard empty-mask fallback | 0.48851 | 8/92 | 0 | 0 | 0.64013 | 25.55 | 92/92 | 0 |
| ResEnc alone | 0.48536 | 6/92 | 2 | 2 | 0.61486 | 53.10 | 90/92 | 1 |
| ResEnc first on empty crop | 0.48938 | 8/92 | 0 | 0 | 0.64211 | 25.46 | 92/92 | 0 |
| ResEnc union | 0.49749 | 4/92 | 0 | 0 | 0.62327 | 54.26 | 92/92 | 1 |

ResEnc alone overlaps 1 of the five scans that both original models missed. The union adds a mean of 4.13 mL of false-positive tumor volume per scan. Compare the paired errors alongside Dice. This experiment uses the same internal folds and does not validate an inference policy on new patients.
