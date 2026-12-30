# Larger training patch trial

The accelerated 25-epoch run finished with best mean tumor Dice **0.19834** at epoch 25. Both follow-ups started independently from that checkpoint and used a fresh AdamW optimizer at 0.0001, one epoch on the same 73 training scans, and validation on the same 19 scans. Both cached half the data and used batches of two inference windows. Validation window size stayed at 96 × 96 × 48 for both. Only the training patch dimensions changed between follow-ups.

| Metric | 25-epoch run, best epoch | Standard patch fine-tune | Larger patch fine-tune |
| --- | ---: | ---: | ---: |
| Training patch (voxels) | 96 × 96 × 48 | 96 × 96 × 48 | 112 × 112 × 64 |
| Mean tumor Dice | 0.19834 | 0.15599 | 0.10679 |
| Scans with zero overlap | 4 | 8 | 9 |
| Training seconds | 49.37 | 50.64 | 56.33 |
| Validation seconds | 110.99 | 110.90 | 119.45 |
| Training plus validation seconds | 160.36 | 161.54 | 175.78 |
| Wall seconds including cache build and startup | — | 225.71 | 238.05 |
| PyTorch peak reserved GPU memory (MiB) | 1722 | 1722 | 1858 |
| Peak GPU temperature sampled every five seconds (°C) | — | 78.5 | 78.8 |

Larger patches contained about 81% more voxels. Relative to the matched standard patch, mean Dice changed by **-4.92 percentage points** and training plus validation time by **+14.24 seconds**.

Keep the standard patch as the default based on this one-epoch comparison. This is one split and one follow-up epoch per setting. The change from the parent checkpoint also includes the additional optimizer steps. No independent test data were evaluated.
