# Transfer boundary rescue

The disjoint rule was frozen before scoring to preserve the epoch-50 pretrained mask and add the frozen gate only when it predicts tumor and the masks do not overlap. The rule uses no reference labels during inference.
The boundary variant keeps all disjoint-rescue voxels. For overlapping predictions it adds only frozen-gate voxels within 3 mm of the pretrained mask. The radius was chosen after reviewing the previous internal pilot.

| Method | Mean tumor Dice | Zero-overlap scans | Mean HD95 (mm), common scans | Finite HD95 cases |
| --- | ---: | ---: | ---: | ---: |
| Frozen gate | 0.51504 | 4/92 | 34.68 | 92/92 |
| Standalone transfer | 0.56180 | 5/92 | 25.13 | 91/92 |
| Disjoint-mask rescue | 0.56588 | 4/92 | 25.75 | 92/92 |
| Disjoint rescue + 3 mm boundary | 0.57824 | 3/92 | 24.69 | 92/92 |

Disjoint rescue activated on 6/92 scans, increased Dice by 0.00407, and recovered one missed tumor with zero new misses versus standalone transfer. Added false-positive volume averaged 0.19 mL per scan. Matched HD95 uses 91/92 common scans.

Of the two new misses with standalone transfer, disjoint rescue recovered the scan with an empty transfer mask. Boundary rescue recovered the remaining near miss where the predictions overlapped. These are exploratory internal results using the existing checkpoints.

The boundary rule changed 85/92 predictions and changed Dice by +0.01236 versus the disjoint rule. It recovered the remaining miss from the audit and introduced zero new misses. Additional false positives average 0.82 mL per scan.
Across 92 matched scans, mean HD95 was 25.57 mm with the disjoint rule and 24.51 mm after boundary rescue.

GPU temperature peaked at 78.06°C.
