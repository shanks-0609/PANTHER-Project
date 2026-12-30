# Pancreas-guided crop inference comparison

The pooled localization audit found that a pancreas-centered box with a 20 mm margin contained at least 95% of the reference tumor in all 12 zero-overlap cases. This exploratory test reran the frozen epoch-52 nnU-Net inside the same type of box on the 19 validation scans used for checkpoint selection. The box came from the largest predicted pancreas component on each original full-volume prediction. If the box could not be constructed or the crop predicted no tumor, the script kept the original mask. The trial used the same weights and native MRI grid. All 19 case identities and the original checkpoint backup hash were verified.

| Metric | Standard inference | Pancreas-guided second pass |
| --- | ---: | ---: |
| Mean tumor Dice | 0.47302 | 0.16758 |
| Zero-overlap scans | 2/19 | 7/19 |
| Empty tumor masks | 0/19 | 0/19 |
| Mean 5 mm surface Dice | 0.58446 | 0.24295 |
| Mean HD95 (mm) | 53.45 | 54.89 |
| Scans with finite distances | 19/19 | 19/19 |
| Mean symmetric surface distance (mm) | 15.04 | 28.23 |

The second pass recovered overlap on **0** prior misses, introduced **5** new misses and used the fallback on **0** scans. Mean Dice dropped by **30.54 percentage points**. The crop pass took **8.27 seconds** with the full-volume masks already available. This is incremental time and excludes the required first pass. The recorded baseline validation time was **45.08 seconds**. PyTorch reserved up to **1072 MiB** in the crop trial. Peak sampled GPU temperature was **53.03 °C** with sparse five-second telemetry.

**Keep standard full-volume inference.** High tumor coverage within a box did not translate to better segmentation when a model trained for full-volume inference was applied to that crop. Changing the input extent also changes normalization context and window placement. This test does not isolate those effects. A crop-trained second stage would be a different experiment, requiring fold-safe localization inputs and comparison against the frozen baseline. No weights were updated, and no claim of generalization is made from this development set.
