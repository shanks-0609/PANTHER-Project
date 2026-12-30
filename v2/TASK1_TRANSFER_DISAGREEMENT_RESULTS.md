# Transfer disagreement rescue

The rule was frozen before scoring to preserve the epoch-50 pretrained mask and add the frozen gate only when it predicts tumor and the masks do not overlap. The rule uses no reference labels during inference.

| Method | Mean tumor Dice | Zero-overlap scans | Mean HD95 (mm), common scans | Finite HD95 cases |
| --- | ---: | ---: | ---: | ---: |
| Frozen gate | 0.51504 | 4/92 | 34.68 | 92/92 |
| Standalone transfer | 0.56180 | 5/92 | 25.13 | 91/92 |
| Disjoint-mask rescue | 0.56588 | 4/92 | 25.75 | 92/92 |

The rule triggered on 6/92 scans, changed Dice by +0.00407, and recovered one missed tumor with zero new misses versus standalone transfer. Added false-positive volume averaged 0.19 mL per scan. Matched HD95 uses 91/92 common scans.

The rule recovered the tumor for which transfer predicted an empty mask. On the other missed tumor, the transfer prediction overlapped the frozen gate and came within 1.68 mm of the reference tumor, so the rule did not trigger. The comparison remains internal. No model was retrained. GPU temperature peaked at 77.25°C.
