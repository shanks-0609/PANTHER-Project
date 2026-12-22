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
