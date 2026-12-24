# Epoch-50 pretrained ResEnc-L comparison

Standalone transfer uses the published pre-MRI initialization and a frozen fold-specific training set. Each run starts at LR 0.001 for 25 epochs, then resumes through epoch 50 at LR 0.0005. Metrics use the held-out MRI grid. Fold 0 informed the recipe. Folds 1–4 test whether the result carries over within the existing dataset.

| Cohort | Scans | Frozen gate Dice | Transfer Dice | Frozen gate misses | Transfer misses | New misses | Recovered misses | Frozen gate HD95 (mm) | Transfer HD95 (mm) | Matched HD95 scans |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fold 0 | 19 | 0.48377 | 0.54965 | 0 | 1 | 1 | 0 | 36.91 | 20.98 | 19 |
| Fold 1 | 19 | 0.51567 | 0.59573 | 0 | 0 | 0 | 0 | 29.21 | 16.83 | 19 |
| Fold 2 | 18 | 0.63374 | 0.63658 | 0 | 0 | 0 | 0 | 34.09 | 40.80 | 18 |
| Fold 3 | 18 | 0.44305 | 0.48307 | 1 | 2 | 1 | 0 | 39.43 | 20.87 | 17 |
| Fold 4 | 18 | 0.50066 | 0.54277 | 3 | 2 | 0 | 1 | 34.21 | 26.64 | 18 |
| Folds 1–4 | 73 | 0.52318 | 0.56497 | 4 | 4 | 1 | 1 | 34.10 | 26.23 | 72 |
| All five folds | 92 | 0.51504 | 0.56180 | 4 | 5 | 2 | 1 | 34.68 | 25.13 | 91 |

A miss is a tumor with zero overlap. HD95 compares only scans with a finite distance under both approaches. This is internal evaluation.
