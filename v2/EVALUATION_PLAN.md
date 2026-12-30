# Evaluation plan

## What the current result measures

The Task 1 development set has 19 diagnostic MRI scans. It has been used for model and checkpoint selection. The historical combined-foreground score and the current tumor-only score measure different targets. Current comparisons use tumor label 1 and original scan coordinates. The repository reports both empty predictions and zero-overlap predictions because a nonempty mask can still miss the tumor.

## Compare changes before scaling them

- Keep the original training split and best checkpoint as the reference for the current sampling trial. Compare paired Dice, overlap failures, 5 mm surface Dice, HD95 and measured runtime.
- Inspect disagreements at the case level. Distinguish a misplaced component from a boundary error and check whether an improvement comes from a few cases. Publish aggregate findings and retain individual scan material locally.
- If an experiment is promising, freeze its configuration and compare it with the standard nnU-Net on patient-grouped splits. Keep all scans from a case together. Perform preprocessing planning, model selection and any unlabeled pretraining using each training partition. Use pooled out-of-fold performance and paired uncertainty intervals as stronger evidence than a single development score. A prospectively frozen external or hidden test remains the strongest check of generalization.
- Report Task 1 diagnostic and Task 2 MR-Linac performance separately. A Task 2 transfer result should be compared with a scratch-trained Task 2 model on identical target splits.

## Benchmark alignment

The official [PANTHER challenge](https://panther.grand-challenge.org/challenge-outcomes/) uses a hidden test across two MRI settings and considers overlap, boundary distances, surface agreement and tumor volume error. Our metrics are useful for local comparisons. The official evaluator or a parity test against it is needed before claiming equivalent scores.

The [challenge report](https://www.sciencedirect.com/science/article/pii/S1361841526002550) also reports that annotation style can affect how a model scores. Preserve difficult examples and avoid treating every reference boundary as equally certain. The [nnU-Net residual encoder presets](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/resenc_presets.md) define a later comparison candidate. Check memory on the 8 GB GPU and count the compute budget if we test it. An alternative architecture should answer a distinct question after the sampling result is understood.

## Presentation

Use a frozen model, a reproducible inference command, an example with reliable alignment, and a documented failure case for the research demo. Keep the public claim scoped to the verified split and label.

## Frozen Task 1 fold protocol

Run `python -m v2.freeze_task1_folds` after auditing the dataset. The five local fold manifests hold out each case proxy exactly once. The original 73/19 development manifest stays in place. The model configuration is frozen across folds. Use the standard plain-convolution 3D full-resolution nnU-Net planner with a 5 GB planning target, 50 epochs from scratch, one optimizer update per training case each epoch, and no inference mirroring. The 50-epoch budget is based on the development run, whose best checkpoint occurred near epoch 52. The fixed-budget run scores each full held-out fold only once, after epoch 50.

For each fold, call `python -m v2.nnunet_dataset <workspace> --split-manifest <fold-manifest>`, run the planner on that workspace's training data only, and run `python -m v2.nnunet_pilot <workspace> --split-manifest <fold-manifest> --epochs 50 --final-only`. The same case-proxy grouping and all prediction rules apply to every fold. Pool case-level predictions only after all five folds complete and report both pooled and per-fold metrics.

The previous model design and budget were informed by this dataset. Treat the resulting estimates as internal cross-validation. A test cohort independent of that development remains necessary for an external performance claim.

## Crop-trained second stage

A retrospective audit found that a predicted-pancreas box with 20 mm margin contained at least 95% of the tumor in 87 of 92 out-of-fold scans. Applying a full-volume checkpoint to crops reduced accuracy. The next experiment trains a separate nnU-Net directly on crops and evaluates it against the existing fold-0 full-volume model for the same fixed 50 epochs.

Use `python -m v2.nnunet_crop_fold <workspace> <fold-manifest> <standard-fold-experiment>` to prepare the data. Training crops come from the training reference pancreas. Held-out crops come from the frozen fold-0 model's predicted pancreas, with full-volume fallback when that mask is absent. Only cropped training scans enter planning. Use the standard 3D full-resolution planner with a 5 GB target, then run `python -m v2.nnunet_pilot <workspace> --split-manifest <workspace>/crop_split.json --epochs 50 --final-only`. Predictions are placed back on their original MRI grids before scoring so any clipped reference tumor still counts as missed.

This is a paired pipeline comparison on one development fold. Cropping can change both model plans and appearance. Compare additional frozen folds only if the initial result gives a reason to pursue the approach.

## Small-tumor continuation

The five joint misses motivate a new training test. The crop boxes included each reference tumor, but both models predicted no overlap. Resume each frozen crop-trained fold for six fixed epochs from its saved epoch-50 optimizer state. Assign double case-sampling weight to the smaller half of tumors based on physical volume in that fold's training labels. Retain the previous patch sampler and augmentation. Use a polynomial restart at a learning rate of 0.001.

Run v2/run_small_tumor_folds.ps1 with the prepared crop workspaces. Evaluate epoch 56 only, with the same held-out scans and native MRI grids. Compare the fixed empty-mask fallback and the previous additive rule with their original results. A candidate meets the requested target only if its mean Dice exceeds 0.500, it introduces no newly missed scans relative to the original additive rule, and mean HD95 falls on the common finite-distance scans.

## Residual Encoder pilot

Prepare fold 0 in a fresh workspace with `python -m v2.nnunet_dataset v2/local/nnunet-resenc-fold0 --split-manifest v2/local/task1-folds/fold-0.json`, then run `v2/run_resenc_fold0.ps1`. The [nnU-Net Residual Encoder M planner](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/resenc_presets.md) uses an explicit 5 GB planning target for this laptop. The resulting architecture and patch plan may differ from the standard configuration. Train from scratch for 50 epochs with the same 73 training scans and score the same 19 held-out scans once. Compare paired Dice, zero-overlap cases, boundary error and runtime before deciding whether to repeat on further folds.
