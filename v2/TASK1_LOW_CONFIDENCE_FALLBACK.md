# Low-confidence crop fallback

The starting point is the [empty-mask fallback](TASK1_EMPTY_CROP_FALLBACK.md) on 92 matched out-of-fold scans. It missed 8 tumors. Full-volume inference overlapped the annotated tumor on **3 of these 8** scans. The remaining 5 had zero overlap with both available masks and cannot be recovered by switching between them. The median annotated tumor volume among the missed scans was 7.99 mL. On the 7 misses with a nonempty crop tumor mask, the closest predicted tumor voxel was a median 30.30 mm from the annotated tumor.

I used the mean tumor-class softmax probability over voxels labeled tumor in each nonempty crop mask as its confidence score. The probability rerun reproduced the saved tumor voxels exactly for all nonempty crop masks. A low-confidence crop is replaced only if the full-volume mask is nonempty. The existing empty-crop rule remains in effect.

| Switch when confidence is at most | Additional switches | Mean tumor Dice | Zero overlap | Recovered versus empty-only | Newly missed versus empty-only |
| --- | ---: | ---: | ---: | ---: | ---: |
| Empty-only | 0 | 0.48851 | 8 | 0 | 0 |
| 0.50 | 0 | 0.48851 | 8 | 0 | 0 |
| 0.60 | 1 | 0.48851 | 8 | 0 | 0 |
| 0.70 | 1 | 0.48851 | 8 | 0 | 0 |
| 0.80 | 4 | 0.48654 | 9 | 0 | 1 |
| 0.90 | 19 | 0.49768 | 9 | 2 | 3 |
| 1.00 | 88 | 0.47035 | 11 | 3 | 6 |

I also scanned all observed confidence cutoffs. The highest-Dice cutoff with **zero newly missed scans** was **0.72765**. Its mean Dice was **0.48872**, with **8/92** missed tumors. It made 2 additional switches and recovered 0 misses.

Allowing changes in which scans were missed while keeping the total at eight or fewer, the best cutoff was **0.89605**. It scored **0.50303**, with **8** total misses. It recovered **2** previous misses and introduced **2** newly missed scans.

| Metric | Full-volume | Empty-only fallback | Best cutoff with zero new misses |
| --- | ---: | ---: | ---: |
| Mean tumor Dice | 0.46489 | 0.48851 | 0.48872 |
| Zero-overlap scans | 12 | 8 | 8 |
| Empty tumor masks | 1 | 0 | 0 |
| Mean 5 mm Surface Dice | 0.59194 | 0.64013 | 0.64043 |
| Mean HD95 (mm) | 52.94 | 25.55 | 25.46 |
| Mean HD95 on the same 92 finite cases (mm) | — | 25.55 | 25.46 |

Choosing the better existing mask using the reference annotation on every scan would give mean Dice **0.53817** under the same empty-mask rule. That is an oracle comparison and cannot be used at inference time. Cutoff selection and evaluation used the same internal scans, so the selected cutoff is exploratory. The softmax statistic is a model score. It has not been calibrated on independent data.
