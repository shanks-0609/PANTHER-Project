# Tumor-centered sampling trial

The epoch-52 nnU-Net checkpoint reached 0.47302 mean tumor Dice on 19 validation scans. Two scans had zero tumor overlap despite nonempty predictions. In a retrospective native-space mask audit, the reference tumors were 3.7 to 8.4 mL. The nearest predicted tumor voxels were 11 to 21 mm from the reference tumors. For the largest predicted component in each scan, that gap was 38 to 53 mm. Most reference tumor voxels lay near the predicted pancreas, but were classified as background or pancreas. More than half of the predicted tumor voxels in each missed scan were over 10 mm from the reference pancreas or tumor. This documents a localization and class-confusion failure in the masks. The study does not establish its specific training cause.

The existing nnU-Net training loader can choose pancreas or tumor when sampling a foreground-centered training patch. The next trial keeps random patches, the training and validation split, the loss, and inference unchanged. It centers foreground-forced crops on the tumor class. It starts with the epoch-52 model, optimizer, and scaler and runs eight additional epochs with polynomial learning-rate decay. It keeps the original checkpoint unless a candidate improves mean tumor Dice with at most two zero-overlap cases.

The [PANTHER winning implementation](https://github.com/MIC-DKFZ/panther) establishes a strong task-specific comparison and used a broader pretraining and ensembling strategy. This local experiment asks a narrower question about training samples. The same development scans informed the choice of experiment and will score it. An improvement on these scans would still need evaluation on independent cases.
## Trial result

The trial completed all eight additional epochs from the incumbent at epoch 52. It used the same 19 validation scans, verified by matching the split fingerprint and case IDs. Epoch 57 achieved the highest candidate Dice. The missed-case budget and mean Dice requirement rejected every candidate, so the incumbent remains selected.

| Validation metric | Incumbent, epoch 52 | Highest candidate Dice, epoch 57 | Final candidate, epoch 60 |
| --- | ---: | ---: | ---: |
| Mean tumor Dice | **0.47302** | 0.46104 | 0.44311 |
| Zero tumor overlap | **2/19** | 3/19 | 3/19 |
| Empty tumor masks | 0/19 | 0/19 | 0/19 |
| Mean 5 mm surface Dice | **0.58446** | 0.56683 | 0.54775 |
| Mean HD95 (mm) | **53.45** | 71.58 | 59.79 |

All 19 scans contributed finite distances. At epoch 60, the two original misses still had zero overlap and one more scan had zero overlap. Per-case results for epoch 57 were not retained, so the recovery and new-miss counts apply to the final candidate only. Epoch 57 took 73.27 seconds for training and validation. The full trial took 9.91 minutes. The highest sampled GPU temperature was 77.97°C and sampled memory peaked at 4,310 MiB.

The epoch-52 incumbent and epoch-60 trial checkpoint were both backed up and verified by SHA-256. The highest-scoring trial epoch did not meet the promotion criteria and was not saved as a separate model. The result covers this continuation and development split. A matched control continuation would be necessary to isolate the effect of sampling from the additional optimizer updates.

Keep standard sampling and inference for the incumbent. Larger patches, mirroring, and this short tumor-centered continuation have all failed to improve the selected model in their respective comparisons. The next meaningful step is to freeze the incumbent recipe, compare on patient-grouped splits, and quantify localization and boundary errors on cases outside that development loop. See the [evaluation plan](EVALUATION_PLAN.md).
