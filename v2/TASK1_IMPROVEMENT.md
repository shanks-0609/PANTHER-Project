# Task 1 improvement pipeline

| Stage | Status | Comparison |
| --- | --- | --- |
| Freeze the reference | Complete | Existing five-fold gated pipeline, mean tumor Dice 0.51504 on 92 internal scans. |
| Fold 0, epochs 51–100 | Complete | Standalone ResEnc scored 0.48239 Dice versus 0.49606 at epoch 50 on the same 19 scans. |
| Epoch-100 comparison | Complete | Gate scored 0.48747 Dice versus 0.48377, with one new miss. Mean matched HD95 dropped from 36.91 to 30.93 mm. The real MRI demo exported a binary mask on the input grid. |
| Fold 0, epochs 101–150 | Complete | Gate scored 0.48399 Dice, with one new miss versus epoch 50 and 31.37 mm HD95. GPU peaked at 78.84°C during the resumed run. |
| Fold 0, optional 20-epoch extension | Stopped | Epoch 150 lost 0.00348 Dice and increased HD95 by 0.44 mm versus epoch 100. It failed the +0.005 Dice and boundary requirements. |
| Fold 0, checkpoint ensemble | Complete | The equal-weight epoch-50/100/150 logit ensemble scored 0.48661 Dice (+0.00284), with one new miss versus epoch 50 and 30.82 mm matched HD95. |
| Expand to folds 1–4 | Closed for this pilot | No candidate improved mean gated Dice by at least 0.02 on fold 0 with zero new misses and no increase in matched HD95. |
| Transfer initialization | Complete | On fold 0, epoch-25 transfer scored 0.52530 Dice standalone and 0.50290 through the gate. Matched scratch scored 0.00000 standalone and 0.46919 through the gate. |
| Additive transfer at epoch 25 | Complete | Preserve the original gated mask and add the new gated voxels. Dice rose from 0.48377 to 0.49033, with zero new misses and HD95 down from 36.91 to 33.02 mm. The Dice gain fell short of the expansion criterion. |
| Transfer extension to epoch 50 | Complete | Standalone Dice 0.54965. Replacement Dice 0.51104, one new miss, HD95 20.67 mm. Additive Dice 0.49565, zero new misses, HD95 31.18 mm. |
| Transfer extension to epoch 70 | Complete | Standalone Dice 0.53087. Replacement Dice 0.50700, one new miss, HD95 20.55 mm. Additive Dice 0.49525, zero new misses, HD95 30.97 mm. |
| Further transfer epochs | Stopped | Epoch 70 fell short of the 0.005 gain over epoch 50. Keep the frozen five-fold reference. |

The earlier short small-tumor weighting continuation degraded Dice. This experiment tests a longer standard ResEnc continuation while preserving the current reference. The pilot is a development decision on reused folds. Any five-fold follow-up will report the complete paired cohort and its internal scope.

Neither continued checkpoint nor the logit ensemble qualified for expansion. Keep the frozen five-fold result as the reference. The published transfer archive includes a 1.53 GB pre-MRI checkpoint separately from Task 1 and Task 2 models. Only the pre-MRI checkpoint is under consideration, with a multimodal foundation initialization and CT lesion specialization. Verify foundation data provenance and plan compatibility before drawing a local holdout conclusion. [Model release](https://zenodo.org/records/17212158)

The foundation model was released in September 2024, before the public PANTHER training release. The documented CT specialization uses MSD and PANORAMA. The transfer pilot excludes both released PANTHER MRI model archives. The official ZIP metadata was retrieved, and the six-stage ResEnc-L network builds on CPU. The pilot keeps fold-0 preprocessing and uses a 64 × 96 × 128 patch with batch size 1. Verify exact checkpoint compatibility and GPU memory before a full run. Use a matched scratch control with the same plan, initial LR, and training duration. [Foundation release](https://zenodo.org/records/13753413) · [PANTHER dataset release](https://zenodo.org/records/15192302)

Both 25-epoch arms used the same ResEnc-L architecture, patch, fold, optimizer schedule and update budget. The scratch model predicted no tumor on any of the 19 held-out scans. Transfer reached 0.52530 standalone Dice with one missed scan. The transfer replacement introduced one new miss versus the frozen gate, even with a +0.01913 Dice gain and lower HD95 at 28.09 mm. The additive variant avoided that new miss. GPU temperature peaked at 78.72°C during the matched run. The large short-budget initialization effect supports one further transfer block, while the paired gating results determine whether to expand it across folds.

At epoch 50, neither rule passed the expansion criterion. Replacement gained 0.02728 against the fold-0 frozen reference but retained one new miss. Additive gained 0.01189 without a new miss. Against the epoch-25 additive result, it surpassed the 0.005 continuation threshold and reduced HD95 from 33.02 to 31.18 mm. GPU temperature peaked at 79.03°C during the extension.

Epoch 70 reduced matched HD95 slightly while losing Dice in both replacement and additive scoring. The additive rule lost 0.00040 Dice against epoch 50 on the same 19 scans. GPU temperature peaked at 78.75°C for the epoch-70 run. The best pilot candidate with zero new misses remains epoch-50 additive at 0.49565 Dice and 31.18 mm HD95 versus 0.48377 and 36.91 mm for the fold-0 reference. The verified five-fold result remains 0.51504 Dice and 34.40 mm HD95 across 92 scans. The pilot has not established a better pooled model or reached the 0.90 target.

The project target is near 0.90 mean tumor Dice, with fewer misses and lower matched HD95. The original evaluator combined pancreas and tumor into one foreground class, so a score from that evaluator measures combined overlap. The Task 1 challenge-winning method reported 0.661 internal cross-validation tumor Dice with staged fine-tuning and ensembling. Treat 0.90 as a research goal and report measured progress against 0.51504 on the same folds. If longer training plateaus, investigate transfer initialization with verified provenance and keep each validation fold out of MRI pretraining. [PANTHER method paper](https://arxiv.org/abs/2508.21775) · [Implementation](https://github.com/MIC-DKFZ/panther)

Fold 0 uses 73 updates per epoch, so 150 epochs amount to about 10,950 updates. The upstream nnU-Net trainer configures 250 updates per epoch and 1,000 epochs. [Upstream trainer](https://github.com/MIC-DKFZ/nnUNet/blob/master/nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py)

The trainer checks GPU temperature between epochs. At 80°C it waits for the GPU to cool to 75°C or lower, and it stops if that takes over five minutes. A separate sampler records GPU temperature, memory and utilization every five seconds. The local runner starts scoring when each training stage finishes. Agent checks are scheduled around each stage's estimated completion. If a run is still active, estimate its remaining time from completed epochs and schedule one follow-up near that time. During quiet monitoring, inspect only the PID, latest epoch, errors, and score summary.

## Run on a prepared fold

```powershell
$python = 'v2/local/nnunet-env/Scripts/python.exe'
& $python -m v2.nnunet_pilot v2/local/nnunet-resenc-fold0 --split-manifest v2/local/task1-folds/fold-0.json --resume <epoch-50-experiment>/best.json --resume-lr 0.001 --epochs 100 --final-only
& $python -m v2.score_resenc_continuation 0 <epoch-100-experiment> v2/local/resenc-long-fold0.json
```

The scorer reads the verified epoch-50 replay and checks its exact held-out case set and fallback scores. It keeps the paired comparison local until aggregate results are reviewed.

## Standalone transfer across all five folds

All four remaining folds completed the epoch-50 pilot recipe. Each fold started from the same verified pre-MRI checkpoint. Training used batch size 1 and a 64 × 96 × 128 patch, with 25 epochs at initial LR 0.001 followed by a 25-epoch continuation at restart LR 0.0005. The pooled comparison verified 92 distinct held-out scans. [Paired results](TASK1_TRANSFER_POOLED_RESULTS.md)

Standalone transfer improved mean Dice in every fold. Across all 92 scans it reached 0.56180 Dice and 25.13 mm matched HD95, compared with 0.51504 and 34.68 mm for the frozen gate. It recovered one missed tumor and introduced two new misses. On the 73 scans from folds 1–4, it reached 0.56497 versus 0.52318 Dice, with four misses in each arm and matched HD95 of 26.23 versus 34.10 mm. The existing demo default remains in place given the missed-tumor tradeoff.

GPU temperature peaked at 78.38°C during folds 1–4. Training and scheduled checks are complete.

## Transfer disagreement rescue

The pilot audited the two tumors newly missed by standalone transfer. The fixed rule starts with the pretrained mask and adds the frozen gate only when it has tumor voxels and the two masks have no overlap. On the same 92 scans, the rule reached 0.56588 tumor Dice and four misses, compared with 0.56180 and five misses for standalone transfer. Matched HD95 was 25.75 mm versus 25.13 mm. [Paired rescue results](TASK1_TRANSFER_DISAGREEMENT_RESULTS.md)

```powershell
python -m v2.score_transfer_disagreement --out v2/local/transfer-ct/disagreement
```

### Boundary rescue follow-up

The remaining audited miss was a near miss, with the pretrained mask 1.68 mm from the reference tumor, and the two prediction masks overlapped. The new internal experiment freezes a 3 mm margin before scoring. On overlapping masks, it adds only frozen-gate voxels within that physical distance of the pretrained mask, while preserving the disjoint-rescue behavior. Replay all 92 scans and verify the original disjoint scores before comparing Dice, misses, matched HD95 and added false-positive volume. The prior audit informed the margin, so these results are exploratory.

The boundary rule recovered the remaining audited miss with zero new misses. It reached 0.57824 mean Dice and three misses across 92 scans, with mean HD95 of 24.51 mm versus 25.57 mm for disjoint rescue on the same 92 scans. The rule added 0.82 mL of false-positive volume per scan on average beyond disjoint rescue. This is the current internal Task 1 research leader. The frozen gate reached 0.51504 Dice, four misses, and 34.40 mm HD95 on all 92 scans. Independent validation of the boundary rule is pending. [Paired boundary results](TASK1_TRANSFER_BOUNDARY_RESULTS.md)

A replay of all four live checkpoints reproduced the archived component masks and boundary scores on all 92 scans using the archived label-spacing convention. The export uses MRI spacing at the 3 mm cutoff and scored 0.57802 mean tumor Dice, three misses, 24.53 mm HD95, and 0.74044 surface Dice at 5 mm on the same scans. It recovered one miss against the frozen gate with zero new misses.

```powershell
python -m v2.score_transfer_disagreement --near-boundary --out v2/local/transfer-ct/boundary
```

Export the research candidate with the four matching checkpoints from one fold. For an internal case, choose its held-out fold.

```powershell
$python = 'v2/local/nnunet-env/Scripts/python.exe'
& $python -m v2.predict_task1 "path/to/image.mha" "path/to/new-mask.mha" --fold 0 --arm transfer-boundary
& $python -m v2.validate_resenc_external --include-transfer --out v2/local/transfer-replay
```

## Crop-trained transfer

The crop pilot trained the same ResEnc-L architecture on fold-0 pancreas crops with the same pre-MRI weights, patch and batch sizes, 50-epoch budget, and two-stage learning-rate schedule as full-volume transfer. Validation crops were defined by the frozen standard model. Scoring used the original MRI grids. Fold 0 passed the expansion screen against full-volume transfer, improving Dice from 0.54965 to 0.57843 with zero new misses and reducing matched HD95 from 20.98 to 16.54 mm.

All five folds completed. Across 92 scans, crop transfer reached 0.57563 mean Dice with six misses. Standalone full-volume transfer scored 0.56180 with five misses, and live boundary rescue scored 0.57802 with three misses. In 91 scans with a finite distance under crop transfer and boundary rescue, crop transfer reduced mean HD95 from 24.15 mm to 17.29 mm. Its three additional misses against boundary rescue favor the boundary pipeline as the current research candidate. The paired Dice difference was −0.00239 with a 95% bootstrap interval of −0.04188 to +0.03564. This remains an internal comparison. [Fold and pooled results](TASK1_CROP_TRANSFER_RESULTS.md)
