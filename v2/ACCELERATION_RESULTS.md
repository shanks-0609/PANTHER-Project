# Task 1 full-epoch performance comparison

Both runs trained from scratch on the same 73 scans and validated on the same 19. The accelerated run cached half of the preprocessed volumes in RAM and processed two overlapping windows per GPU pass in validation.

| Metric | Original epoch 1 | Accelerated epoch 1 |
| --- | ---: | ---: |
| Training time (s) | 93.4 | 49.23 |
| Full validation time (s) | 122.51 | 111.47 |
| Training and validation (s) | 215.91 | 160.7 |
| Tumor Dice | 0.000623 | 0.000878 |
| Zero-overlap scans | 16 | 12 |
| PyTorch peak reserved GPU memory (MiB) | 1096 | 1722 |

Training plus validation changed by 25.6% in favor of the accelerated run. The accelerated process took 222.3 s from launch to exit, including about 62 s for startup, cache building, checkpoint writing and sampling delay. The original run recorded phase timings only. The cache is built once per process.

Sampled peaks were 13.09 GiB of process RAM, 1844 MiB of device-wide VRAM and 80.41 degrees Celsius. Minimum available system RAM was 5.9 GiB. Sampled average CPU use was 43.4% of all logical CPUs, and average GPU activity was 36.4%. Four-second samples can miss brief peaks. This timing compares one epoch per configuration. One-epoch Dice can vary with numerical effects and patch sampling.

Proceed with a fresh 25-epoch accelerated run on the same split.
