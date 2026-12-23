# Task 1 crop-trained nnU-Net

## Fold 0 paired comparison

Both pipelines trained for 50 fixed epochs on the same training scans and evaluated the same 19 held-out scans once. Crop geometry was checked against training pancreas references and the standard model's held-out pancreas predictions. Candidate output masks were verified on the original MRI grids. The candidate checkpoint, plans and metadata were copied and hash-verified.

| Metric | Full-volume training | Crop training |
| --- | ---: | ---: |
| Mean tumor Dice | 0.42615 | 0.45070 |
| Median tumor Dice | 0.51413 | 0.43829 |
| Zero-overlap scans | 3/19 | 2/19 |
| Empty masks | 0 | 1 |
| Mean 5 mm Surface Dice | 0.58459 | 0.60782 |
| Mean HD95 (mm) | 51.08 | 27.86 |
| Scans with finite distances | 19/19 | 18/19 |
| Mean HD95 on the same 18 finite-distance scans (mm) | 51.23 | 27.86 |
| Training plus final scoring after setup (min) | 24.20 | 18.05 |
| Volume RMSE (mL) | 18.84 | 20.35 |

The candidate recovered 2 original misses and introduced one new miss. Dice improved on 10 scans and decreased on 8. The mean paired change was +2.45 percentage points. Peak sampled GPU temperature was 80.00°C and peak device memory was 3313 MiB for the crop run. The reported crop run time and final scoring time exclude the standard model inference needed to define the boxes. This is a pipeline comparison on one development fold, and plan differences and training-versus-inference crop sources are part of the tested configuration.

Fold 0 supports checking the candidate on another frozen fold. Mean Dice and overlap failures improved, while median Dice fell, one mask became empty, and volume RMSE increased. Full-volume inference remains the incumbent pending replication.
