# PANTHER · Pancreatic tumor segmentation on MRI

The project asks how closely a model can trace a pancreatic tumor on a 3D MRI. A useful first check is whether it can distinguish the tumor from the surrounding pancreas.

**Use [v2](v2/) for new experiments.** The original implementation merged both structures. Its foreground scores cannot establish tumor accuracy. The original project and demo are historical artifacts. The corrected Task 1 benchmark uses a fixed 73/19 development split with tumor-only scoring on the original MRI grid.

## Current evidence

| Result on the 19-scan development split | Mean tumor Dice | Zero-overlap scans |
| --- | ---: | ---: |
| [Attention U-Net after 25 epochs](v2/PATCH_SIZE_RESULTS.md) | 0.19834 | 4/19 |
| [nnU-Net after 25 epochs](v2/NNUNET_25_EPOCH_RESULTS.md) | 0.39761 | 4/19 |
| [Continued nnU-Net, best at epoch 52](v2/NNUNET_CONTINUATION_RESULTS.md) | **0.47302** | **2/19** |
| [Same epoch-52 checkpoint with mirroring](v2/NNUNET_MIRRORING_RESULTS.md) | 0.46527 | 3/19 |

The best verified configuration uses the epoch-52 checkpoint and standard inference. The [tumor-centered sampling trial](v2/NNUNET_TUMOR_SAMPLING.md) tests a training change motivated by its two missed tumors.

The 19 scans are a development set because they guided checkpoint selection, early stopping and experiment choice. These scores cannot be ranked against the hidden challenge test. See the [evaluation plan](v2/EVALUATION_PLAN.md).

## What counts as progress

| Stage | Minimum evidence before proceeding |
| --- | --- |
| Data | Match each image to its mask by ID. Check size, position, direction, spacing and labels. Keep validation cases out of supervised training and pretraining. |
| Pipeline | Pass the automated tests, including checkpoint reload and mask export. Verify finite loss and nonzero finite gradients on real patches from both tasks. |
| Learning | On one fixed training patch, require lower loss and tumor Dice of at least 0.50 after 100 updates. Check for a nonempty prediction on that training scan. This is a debugging threshold, not an accuracy claim. |
| Pilot | Run one complete Task 1 epoch. Reload the checkpoint, verify its score on all 19 validation cases and count missed tumors. Inspect a typical case and the largest errors before scaling up. |
| Baseline | Compare with a matched nnU-Net run on identical splits and metrics. Include empty predictions, variation across cases, peak memory and inference time. Compare Task 2 transfer against training from scratch. |
| Demo | Require aligned masks, reproducible results and documented failure cases. Use only approved examples. Research use only. |

## Data

Use the [PANTHER dataset](https://zenodo.org/records/15192302) under the repository root. Keep the original MHA files unchanged. Each task needs ImagesTr and LabelsTr. Task1 also needs ImagesTr_unlabeled.

| Local audit | Training | Validation | Eligible unlabeled |
| --- | ---: | ---: | ---: |
| Task 1 · Diagnostic MRI | 73 | 19 | 290 |
| Task 2 · MR-Linac | 40 | 10 | — |

The audit found 142 aligned image and mask pairs. All masks contained background (0), tumor (1) and pancreas (2). The first filename field is a proxy for patient identity. The seeded split excluded 77 of 367 unlabeled scans by case ID. The audit reads MRI headers and all mask values. It cannot verify identity beyond those IDs or the quality of annotations.

## Run from the repository root

Tested with Python 3.14 and PyTorch 2.10.0 with CUDA 12.8. Install a PyTorch build compatible with your GPU before installing the remaining dependencies. Keep the data and local runs out of version control.

~~~powershell
python -m pip install -r v2/requirements.txt
python -m unittest discover -s v2 -v
python -m v2.data_audit
python -m v2.train --task 1 --smoke
python -m v2.train --task 2 --smoke
python -m v2.train --task 1 --pretrain --smoke
python -m v2.check_learning
~~~

Start the supervised pilot without pretraining to isolate the baseline.

~~~powershell
python -m v2.train --task 1 --epochs 1
python -m v2.evaluate v2/local/runs/<run-id>/best.pt --export
~~~

Replace the placeholder with the run directory printed by training. Each run has its own configuration, history and best weights. Re-audit after any data change. The checkpoint fingerprint covers the split manifest including its local path, not the MRI file contents. Keep the dataset fixed throughout comparisons.

Optional experiments use --pretrain for masked reconstruction on Task 1 and --init followed by a checkpoint path for encoder initialization or supervised Task 1 to Task 2 transfer. Legacy weights are incompatible.

## Reading the results

Tumor Dice measures overlap from zero to one. Validation and evaluation use the same overlapping windows and restore predictions to the original scan grid. Only class 1 counts. Export writes binary tumor masks. Reports include volume RMSE in mL, 5 mm surface Dice, mean symmetric surface distance and 95th percentile Hausdorff distance. Surface distances use boundary voxel centers with physical spacing. Empty predictions receive zero overlap on tumor cases and have undefined distances. Reports include the count of finite distances.

These are local validation metrics. The [challenge](https://panther.grand-challenge.org/challenge-outcomes/) used hidden test data. Local surface calculations have not been verified against the official evaluator.

## Using more GPU memory and RAM

Sliding-window batch size controls how many MRI patches are processed together during validation. The RAM cache reuses deterministic preprocessing for a fraction of the dataset. Random patch sampling and augmentation still run each epoch.

For the RTX 5060 Laptop GPU and 32 GB system RAM, start a new experiment with two patches per validation pass and cache half the scans if enough RAM is free.

~~~powershell
python -m v2.train --task 1 --epochs 15 --sw-batch-size 2 --cache-rate 0.5
~~~

A one-scan CUDA spot check, with another training process running, measured median inference times of 9.05, 7.02, 7.29 and 6.89 seconds for batches of 1, 2, 4 and 8. Peak reserved memory was about 0.60, 1.00, 2.10 and 4.05 GiB respectively in the benchmark process. Batch 2 used substantially less memory than batch 8 for similar timing. In this test, batching produced about 0.998 Dice agreement with the batch-1 tumor mask. This agreement measures the difference between the predictions. Accuracy is measured separately against the reference masks.

A cache spot check on one real scan reduced repeat patch preparation from 1.35–1.41 seconds to about 0.05 seconds after cache construction. Matching random seeds produced identical patches in the cached and uncached paths. Whole-run gains still need measurement. Half-dataset caching is estimated to use around 6 GiB for the resampled Task 1 arrays, plus normal process overhead.

Evaluate official experiment comparisons with the checkpoint run's validation batch size. Both flags default to the original settings, and a running Python process keeps the settings it started with.
