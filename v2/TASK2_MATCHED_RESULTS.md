# Task 2 MR-Linac development comparison

Each arm trained for 25 epochs on the same 40 scans with the same optimizer settings. Transfer started from the compatible supervised Task 1 checkpoint. Both arms selected their best checkpoint on these same 10 development scans.

| Arm | Selected epoch | Tumor Dice | Zero-overlap scans | 5 mm Surface Dice | Matched HD95 (mm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scratch | 17 | 0.05974 | 3/10 | 0.09127 | 159.52 |
| Task 1 transfer | 13 | 0.03592 | 5/10 | 0.06617 | 136.27 |

Scratch led on mean tumor Dice. Transfer changed Dice by -0.02382 versus scratch and introduced 3 new misses while recovering 1. Matched HD95 uses 9/10 scans. Independent Task 2 performance is unknown.

## Crop and pancreas localization follow-up

A 20 mm crop around the largest predicted pancreas component retained at least 95% of the tumor on three scratch scans and one transfer scan. Clipping existing predictions increased the miss counts to seven and nine respectively.

The pancreas-only localizer trained on the same 40 scans with a fixed whole-volume grid. At epoch 30, pancreas Dice was 0.12808, target coverage reached 95% in 4/10 scans, and the worst crop retained 34.3% of the tumor. After 60 additional epochs with a fresh optimizer, pancreas Dice fell to 0.07552, sufficient coverage fell to 3/10 scans, and the worst crop retained just 4.5%. Both failed the coverage screen.

Run the localizer after auditing the 40/10 Task 2 split.

```powershell
python -m v2.train_task2_localizer --epochs 30
python -m v2.train_task2_localizer --epochs 60 --resume-weights v2/local/task2-localizer/checkpoint.pt --out v2/local/task2-localizer-90
```
