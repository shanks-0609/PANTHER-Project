# Task 1 native-signal diagnostic on persistent misses

This retrospective diagnostic uses the frozen native-grid references. It measures tumor volume and within-scan relative signal using the median tumor minus median pancreas intensity divided by the pancreas interquartile range. It also checks saved crop coverage and nearest-voxel distance for nonempty missed predictions. These statistics describe image signal and localization. They do not establish why a particular tumor was missed.

| Cohort | Volume median (min–max), mL | Relative signal median (min–max) | Fully covered by crop |
| --- | ---: | ---: | ---: |
| All held-out scans | 8.27 (1.51 to 204.25) | -0.50 (-3.12 to 1.07) | 83/92 |
| Three joint misses | 3.54 (2.63 to 8.40) | 0.90 (-0.60 to 1.07) | 3/3 |

2 of the three missed predictions were nonempty. The nearest predicted voxel was 40.1 to 42.4 mm from reference tumor voxels on those scans. The other prediction was empty.
