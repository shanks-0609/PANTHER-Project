# Additive tumor rescue on 92 Task 1 scans

The [empty-mask fallback](TASK1_EMPTY_CROP_FALLBACK.md) missed eight tumors. Both models had zero overlap on **5** of them. All 5 reference tumors were completely inside the crop boxes. Within these tumors, the 95th-percentile crop tumor probability ranged from **0.000 to 0.002**. The crop locations alone did not solve localization.

These retrospective rules preserve every voxel of the empty-mask fallback. The full-volume union includes every full-volume tumor voxel. The gated union adds them only when mean probability within the crop tumor is at most 0.90, a cutoff included in the preceding confidence sweep. The soft-focus variants add one candidate region of at least 0.25 mL, within 10 mm of the predicted pancreas, chosen by total tumor probability. The tested tumor probability cutoffs are 0.25, 0.30 and 0.35. Candidate selection uses predictions only. All saved crop tumor masks were reproduced by the probability rerun before scoring.

| Development rule | Mean tumor Dice | Misses | Joint misses recovered | New misses | Mean 5 mm Surface Dice | Mean HD95 (mm) | Mean added false-positive volume (mL) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Empty-mask fallback | 0.48851 | 8 | 0 | 0 | 0.64013 | 25.55 | 0.00 |
| Full-volume union | 0.48743 | 5 | 0 | 0 | 0.61627 | 55.53 | 3.71 |
| Confidence-gated union (0.90) | 0.49758 | 6 | 0 | 0 | 0.64225 | 32.78 | 1.16 |
| Crop soft focus (0.25) | 0.49380 | 8 | 0 | 0 | 0.64453 | 25.42 | 0.26 |
| Crop soft focus (0.30) | 0.49261 | 8 | 0 | 0 | 0.64383 | 25.42 | 0.19 |
| Crop soft focus (0.35) | 0.49153 | 8 | 0 | 0 | 0.64244 | 25.54 | 0.12 |
| Gated union + soft focus (0.25) | 0.50069 | 6 | 0 | 0 | 0.64497 | 32.66 | 1.41 |
| Gated union + soft focus (0.30) | 0.49999 | 6 | 0 | 0 | 0.64467 | 32.66 | 1.34 |
| Gated union + soft focus (0.35) | 0.49944 | 6 | 0 | 0 | 0.64370 | 32.78 | 1.28 |


The highest-Dice tested candidate was **Gated union + soft focus (0.25)** at **0.50069**, with **6** misses, **0** joint misses recovered and **zero new misses**. All 92 baseline masks were nonempty and all rules kept them, so the boundary means use the same 92 scans. Checkpoint backups and the shared audited split were verified. Candidate comparison and selection used these same internal folds. Independent performance remains unmeasured.

## Interpretation

The highest-scoring candidate crossed 0.500 on this internal comparison and reduced total misses from eight to six. The recovered scans already had overlap from the full-volume model. All five joint misses persisted, and the near-zero crop tumor probabilities inside their reference masks provided little support for a probability-based rescue. Mean HD95 increased from 25.55 to 32.66 mm and the rule added 1.41 mL of false-positive volume per scan on average. Keep the empty-mask fallback as the current reference and treat the additive candidate as an exploratory result.
