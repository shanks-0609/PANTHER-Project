# nnU-Net and Attention U-Net on the same 19 MRI scans

The nnU-Net experiment trained from scratch for 15 short 3D full-resolution epochs. Each epoch used 73 optimizer updates at batch size 2. The Attention U-Net used 73 updates at batch size 1. All runs used the same 73 training scans and 19 held-out scans. nnU-Net planning used training scans only.

## Best tumor overlap and median epoch time

| Run | Best epoch | Mean tumor Dice | Zero-overlap scans | Median training (s) | Median validation (s) | Median train + validation (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Attention U-Net, 15 epochs | 15 | 0.17368 | 2/19 | 89.22 | 123.31 | 212.04 |
| Attention U-Net, 25 epochs | 25 | 0.19834 | 4/19 | 48.13 | 107.53 | 154.66 |
| nnU-Net, 15 epochs | 15 | 0.15837 | 6/19 | 27.07 | 41.59 | 68.60 |

Relative to Attention U-Net, nnU-Net changed mean Dice by **-1.53 percentage points** at the 15-epoch budget and **-4.00 percentage points** relative to the 25-epoch reference. The best nnU-Net checkpoint produced 0 empty tumor masks. The first nnU-Net epoch with any reference tumor overlap was 14.

Median measured train-plus-validation time was **67.6% shorter** for nnU-Net than for the 15-epoch Attention U-Net. nnU-Net validation includes preprocessing, native mask export and scoring. Attention U-Net validation computes native-grid Dice without writing masks. Patch sizes, batch sizes, spacing and optimization differ. These are budgeted pipeline comparisons using a single development split.

## Hardware

Peak sampled device memory was 4348 MiB and peak sampled GPU temperature was 83.19°C. PyTorch reserved up to 4228 MiB during training. Cooling pauses totaled 0 seconds. Five-second temperature samples can miss short spikes. Checkpoint and patch diagnostics are outside the phase timings.

## nnU-Net validation by epoch

| Epoch | Mean tumor Dice | Empty predictions | Zero-overlap scans | Train + validation (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.00000 | 19 | 19 | 65.59 |
| 2 | 0.00000 | 19 | 19 | 67.00 |
| 3 | 0.00000 | 19 | 19 | 65.83 |
| 4 | 0.00000 | 19 | 19 | 66.21 |
| 5 | 0.00000 | 19 | 19 | 67.08 |
| 6 | 0.00000 | 19 | 19 | 70.50 |
| 7 | 0.00000 | 19 | 19 | 70.30 |
| 8 | 0.00000 | 19 | 19 | 69.66 |
| 9 | 0.00000 | 19 | 19 | 68.78 |
| 10 | 0.00000 | 19 | 19 | 68.73 |
| 11 | 0.00000 | 19 | 19 | 68.60 |
| 12 | 0.00000 | 19 | 19 | 68.57 |
| 13 | 0.00000 | 19 | 19 | 68.55 |
| 14 | 0.04108 | 8 | 9 | 68.92 |
| 15 | 0.15837 | 0 | 6 | 68.78 |
