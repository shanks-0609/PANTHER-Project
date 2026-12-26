# nnU-Net short diagnostic MRI pilot

nnU-Net v2.9.1 ran one bounded epoch of 73 optimizer updates on the same 73 training scans used by the Attention U-Net. Planning and preprocessing used those 73 scans only. The final evaluation used the same 19 held-out scans and computed tumor Dice on the original MRI grids. The split fingerprint and all validation case identities matched the Attention U-Net evaluation.

| Model and training budget | Mean tumor Dice | Scans with zero overlap | Training time for measured epoch |
| --- | ---: | ---: | ---: |
| Attention U-Net, accelerated run at epoch 1 | 0.00102 | 13/19 | 48.29 s |
| nnU-Net, one short epoch | 0.00000 | 19/19 | 28.62 s |
| Attention U-Net, accelerated run at epoch 25 | 0.19834 | 4/19 | 49.37 s |

The nnU-Net training phase was approximately **41% shorter** than the Attention U-Net first epoch. All 19 nnU-Net tumor masks were empty. Its full held-out evaluation took 39.65 seconds, including preprocessing, inference, export and metrics.

Both first-epoch rows used 73 optimizer updates. nnU-Net used batch size 2 and a 40 × 160 × 192 patch in z, y, x order. Attention U-Net used batch size 1 and its existing 96 × 96 × 48 patch in x, y, z order. These are timings for two complete configurations on this laptop. The systems used different preprocessing, spacing and training methods. Timing excludes one-time preprocessing, initialization and checkpoint writing.

The pilot used the standard plain-convolution 3D full-resolution planner with a 5 GB planning target, one preprocessing worker and sequential held-out inference without mirroring. PyTorch reserved at most 4,046 MiB during training. The highest sampled GPU temperature was 81.72°C. A short pilot establishes fit and runtime. It gives little evidence for ranking trained architectures. The 25-epoch Attention U-Net checkpoint remains the best recorded model on this split.

## Reproduce

Use nnU-Net 2.9.1 in a Python environment with CUDA PyTorch and the dependencies in v2/requirements.txt. Start with the existing audited split and a fresh local workspace.

~~~powershell
python -m v2.nnunet_dataset v2/local/nnunet-pilot
$work = (Resolve-Path v2/local/nnunet-pilot).Path
$env:nnUNet_raw = Join-Path $work raw
$env:nnUNet_preprocessed = Join-Path $work preprocessed
$env:nnUNet_results = Join-Path $work results
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
nnUNetv2_plan_and_preprocess -d 771 -c 3d_fullres -np 1 -npfp 1 -gpu_memory_target 5 --verify_dataset_integrity -overwrite_plans_name Panther5GB --no_pbar
python -m v2.nnunet_pilot v2/local/nnunet-pilot
~~~

The local workspace holds copied training data, plans, weights, exported masks and per-scan results. Only the aggregate comparison belongs in the public repository.

For the 15-epoch experiment, reuse the prepared workspace and run `python -m v2.nnunet_pilot v2/local/nnunet-pilot --epochs 15`. Each experiment uses a fresh output directory. Its best checkpoint is selected by full-volume held-out tumor Dice after each epoch. The initial one-epoch pilot remains available in the original workspace.

## Final continuation

Resume from the locally verified epoch-23 report with saved optimizer and CUDA scaler state. This uses the checkpoint learning rate as the starting rate for a fresh polynomial decay. The restart keeps the split and model configuration fixed. It can stop from epoch 50 onward once the best full-volume validation Dice reaches 0.50 or after 15 epochs without a new best, with a cap of 100 total epochs.

~~~powershell
python -m v2.nnunet_pilot v2/local/nnunet-pilot --epochs 100 --resume v2/local/nnunet-pilot/experiment-25-uqicvuo7/best.json --target-dice 0.5 --min-epoch 50 --patience 15
~~~

The resume report and checkpoint paths are local to the workspace. Experiments use separate output directories and save periodic resumable checkpoints.
