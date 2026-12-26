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

## Fold 1 paired comparison

Both pipelines trained for 50 fixed epochs on the same training scans and evaluated the same 19 held-out scans once. Crop geometry was checked against training pancreas references and the standard model's held-out pancreas predictions. Candidate output masks were verified on the original MRI grids. The candidate checkpoint, plans and metadata were copied and hash-verified.

| Metric | Full-volume training | Crop training |
| --- | ---: | ---: |
| Mean tumor Dice | 0.43361 | 0.49256 |
| Median tumor Dice | 0.43983 | 0.50156 |
| Zero-overlap scans | 3/19 | 0/19 |
| Empty masks | 1 | 0 |
| Mean 5 mm Surface Dice | 0.55011 | 0.63358 |
| Mean HD95 (mm) | 31.43 | 26.94 |
| Scans with finite distances | 18/19 | 19/19 |
| Mean HD95 on the same 18 finite-distance scans (mm) | 31.43 | 28.06 |
| Training plus final scoring after setup (min) | 23.25 | 18.01 |
| Volume RMSE (mL) | 52.45 | 52.55 |

The candidate recovered 3 original misses and introduced no new misses. Dice improved on 10 scans and decreased on 9. The mean paired change was +5.89 percentage points. Peak sampled GPU temperature was 79.62°C and peak device memory was 3310 MiB for the crop run. The reported crop run time and final scoring time exclude the standard model inference needed to define the boxes. This is a pipeline comparison on one development fold, and plan differences and training-versus-inference crop sources are part of the tested configuration.

The mean Dice and missed-tumor improvements repeated on fold 1. Fold 0 still had one new miss and both folds had slightly higher volume RMSE. Continue the frozen comparison, with no changes to the protocol.

## Fold 2 paired comparison

Both pipelines trained for 50 fixed epochs on the same training scans and evaluated the same 18 held-out scans once. Crop geometry was checked against training pancreas references and the standard model's held-out pancreas predictions. Candidate output masks were verified on the original MRI grids. The candidate checkpoint, plans and metadata were copied and hash-verified.

| Metric | Full-volume training | Crop training |
| --- | ---: | ---: |
| Mean tumor Dice | 0.58809 | 0.60249 |
| Median tumor Dice | 0.66728 | 0.74317 |
| Zero-overlap scans | 0/18 | 1/18 |
| Empty masks | 0 | 0 |
| Mean 5 mm Surface Dice | 0.73348 | 0.76953 |
| Mean HD95 (mm) | 54.04 | 15.39 |
| Scans with finite distances | 18/18 | 18/18 |
| Mean HD95 on the same 18 finite-distance scans (mm) | 54.04 | 15.39 |
| Training plus final scoring after setup (min) | 23.59 | 18.35 |
| Volume RMSE (mL) | 22.43 | 22.79 |

The candidate recovered 0 original misses and introduced one new miss. Dice improved on 13 scans and decreased on 5. The mean paired change was +1.44 percentage points. Peak sampled GPU temperature was 78.88°C and peak device memory was 3310 MiB for the crop run. The reported crop run time and final scoring time exclude the standard model inference needed to define the boxes. This is a pipeline comparison on one development fold, and plan differences and training-versus-inference crop sources are part of the tested configuration.

## Fold 3 paired comparison

Both pipelines trained for 50 fixed epochs on the same training scans and evaluated the same 18 held-out scans once. Crop geometry was checked against training pancreas references and the standard model's held-out pancreas predictions. Candidate output masks were verified on the original MRI grids. The candidate checkpoint, plans and metadata were copied and hash-verified.

| Metric | Full-volume training | Crop training |
| --- | ---: | ---: |
| Mean tumor Dice | 0.39958 | 0.41176 |
| Median tumor Dice | 0.52504 | 0.43112 |
| Zero-overlap scans | 3/18 | 4/18 |
| Empty masks | 0 | 1 |
| Mean 5 mm Surface Dice | 0.50572 | 0.56487 |
| Mean HD95 (mm) | 81.72 | 30.52 |
| Scans with finite distances | 18/18 | 17/18 |
| Mean HD95 on the same 17 finite-distance scans (mm) | 84.59 | 30.52 |
| Training plus final scoring after setup (min) | 23.69 | 18.64 |
| Volume RMSE (mL) | 11.99 | 8.10 |

The candidate recovered 2 original misses and introduced 3 new misses. Dice improved on 10 scans and decreased on 7. The mean paired change was +1.22 percentage points. Peak sampled GPU temperature was 79.72°C and peak device memory was 3310 MiB for the crop run. The reported crop run time and final scoring time exclude the standard model inference needed to define the boxes. This is a pipeline comparison on one development fold, and plan differences and training-versus-inference crop sources are part of the tested configuration.

## Fold 4 paired comparison

Both pipelines trained for 50 fixed epochs on the same training scans and evaluated the same 18 held-out scans once. Crop geometry was checked against training pancreas references and the standard model's held-out pancreas predictions. Candidate output masks were verified on the original MRI grids. The candidate checkpoint, plans and metadata were copied and hash-verified.

| Metric | Full-volume training | Crop training |
| --- | ---: | ---: |
| Mean tumor Dice | 0.48093 | 0.46736 |
| Median tumor Dice | 0.57137 | 0.56355 |
| Zero-overlap scans | 3/18 | 3/18 |
| Empty masks | 0 | 1 |
| Mean 5 mm Surface Dice | 0.58853 | 0.59352 |
| Mean HD95 (mm) | 46.51 | 24.83 |
| Scans with finite distances | 18/18 | 17/18 |
| Mean HD95 on the same 17 finite-distance scans (mm) | 47.04 | 24.83 |
| Training plus final scoring after setup (min) | 23.73 | 18.91 |
| Volume RMSE (mL) | 12.98 | 12.10 |

The candidate recovered 0 original misses and introduced no new misses. Dice improved on 7 scans and decreased on 8. The mean paired change was -1.36 percentage points. Peak sampled GPU temperature was 77.69°C and peak device memory was 3310 MiB for the crop run. The reported crop run time and final scoring time exclude the standard model inference needed to define the boxes. This is a pipeline comparison on one development fold, and plan differences and training-versus-inference crop sources are part of the tested configuration.

See the [pooled 92-scan comparison](TASK1_CROP_POOLED_RESULTS.md) for the paired result across all five folds.
