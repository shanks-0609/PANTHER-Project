# Task 1 isotropic-spacing pilot

The current crop-transfer recipe uses CT-pretrained ResEnc-L, a 64 × 96 × 128 voxel patch, and approximately 3 × 1.1875 × 1.1875 mm spacing. The winning team's Task 1 ablation reported an improvement from 0.495 to 0.570 Dice when 1 mm isotropic resampling and a larger patch were introduced together. [Published ablation](https://arxiv.org/html/2508.21775v1#S3.SS1)

This pilot changes preprocessing to 1 mm in all directions. It retains the existing architecture, crop fold, batch size, pre-MRI checkpoint and 25+25-epoch schedule. The original patch covers approximately 192 × 114 × 152 mm in z, y, x. The first isotropic patch tested is 192 × 128 × 160 mm, constrained by the architecture's 32-voxel strides. The fit check runs three training updates from the training split, checks peak GPU reservation and tests smaller patches if required. The held-out cases play no part in patch selection.

Use an existing crop workspace with the anisotropic transfer plan and its completed 50-epoch comparison run.

    v2/local/nnunet-env/Scripts/python.exe -m v2.run_isotropic_crop "v2/local/nnunet-cropfold0" --out "v2/local/task1-isotropic/fold-0" --baseline-run "path/to/anisotropic-epoch-50-run" --pretrained "v2/local/transfer-ct/checkpoint_final.pth"

Evaluate mean tumor Dice, new and recovered misses, and matched HD95 in the original MRI grid. Expand only if the pilot increases Dice with zero new misses. If it passes, reuse the chosen patch on the remaining folds with the fixed patch option. Resampling changes voxel representation and the selected patch can also change physical coverage. Report both settings and keep the result scoped to internal evaluation.

The fold-0 pilot passed its expansion rule. See the [paired results](TASK1_ISOTROPIC_RESULTS.md) for the completed folds and the comparison against prior research models. The pooled report includes folds 1–4 separately because fold 0 selected the spacing and patch recipe for expansion.

## Fixed continuation

The epoch-95 experiment resumes each completed isotropic fold from its epoch-50 model, optimizer and gradient scaler at a learning rate of 0.00025. It retains the fold, crop, 1 mm spacing, and 192 × 128 × 160 mm patch. The outer fold is scored at the fixed cap. The optional exploratory extension continues folds 0 and 1 from epoch 95 to 120 at 0.000125. Compare each result with its starting checkpoint and the boundary-rescue reference on the same scans. Report paired Dice, new and recovered misses, matched HD95, and the number of scans with finite distances.

Use the original data checkout when training. Pass an existing path to the trainer's optional experiment-root flag to store outputs on a separate volume. The continuation scorer reads local epoch logs and verifies the source checkpoint, split, fixed cap and case coverage before producing aggregate Markdown.
