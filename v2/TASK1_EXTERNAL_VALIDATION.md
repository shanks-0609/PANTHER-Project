# External validation of the frozen ResEnc gate

| Stage | Status | Completion check |
| --- | --- | --- |
| Select cohort and freeze protocol | Complete | Use PANKCC ICM Montpellier development positives and the existing epoch-50 checkpoints. |
| Replay the internal experiment | Complete | Matched all three published aggregate scores and saved component masks across all 92 held-out scans. |
| Obtain and audit external cohort | Blocked on approved access | Obtain the ICM development data and an authoritative source mapping from the PANKCC dashboard or organizers. Confirm 119 unique ICM positive exams with binary tumor references. |
| Run external inference | Pending | Run each frozen fold's full-volume, crop, and ResEnc predictors sequentially on each eligible case. Save per-fold metrics locally. |
| Pool and publish results | Pending | Report paired metrics, case-bootstrap intervals, distance coverage, and whether the internal target replicated. |

## Frozen protocol

PANTHER Task 1 uses arterial-phase contrast-enhanced T1 MRI. The [PANKCC ICM cohort](https://pankcc.pinkcc.com/challenge/data) matches the modality and provides independent patients and 3D PDAC references. Its common resampling grid and annotation protocol differ from the original training cohort. The PANKCC bundle includes the original 92 PANTHER positives and Duke negatives. Select only source-confirmed ICM positives, before model predictions. Treat the [organizer-reviewed registration](https://pankcc.pinkcc.com/) as an access dependency. Keep images, references, manifests, checkpoints, and per-case output local.

Lock the full-volume prediction, largest predicted pancreas crop with 20 mm padding, empty-crop fallback, and ResEnc gate at tumor probability ≥ 0.80 and physical distance ≤ 20 mm from the full-volume predicted pancreas. Use the same 15 existing epoch-50 checkpoints and disabled mirroring throughout. Compare the fallback, full union, and gated addition. No retraining or threshold tuning is needed. Each ICM case is scored independently by all five frozen model triplets. Average those five Dice values per exam before computing the cohort mean and resample exams for uncertainty. Report fold-specific results and count misses across exam/fold pairs. Use matched finite HD95 estimates alongside their coverage. A replication meets mean gated Dice > 0.50, zero new misses against fallback, and lower matched HD95 than full union. Also report the difference from 0.51504 and paired improvement over fallback.

Pass an explicit local JSON array to the runner for external validation. Each entry specifies a unique case and patient ID, source "ICM Montpellier", and image and label paths relative to the manifest (or absolute). Derive eligibility from the official source mapping and verify cohort provenance before making the manifest. Run from the original project directory with the nnU-Net Python environment. Save outputs under the ignored v2/local directory. Use a fresh output directory if inputs or checkpoints change.

## Internal replay

The GPU replay finished in 8.83 minutes across all five folds. The full-volume, crop, and ResEnc masks matched their saved counterparts for each scan. All three arms matched the published mean Dice, zero-overlap counts, and mean HD95 at the reported precision.

| Rule | Mean tumor Dice | Zero overlap | New misses | Mean HD95 (mm) |
| --- | ---: | ---: | ---: | ---: |
| Empty-crop fallback | 0.48851 | 8/92 | 0 | 25.55 |
| Full union | 0.49749 | 4/92 | 0 | 54.26 |
| Frozen ResEnc gate | 0.51504 | 4/92 | 0 | 34.40 |

Independent evaluation is awaiting organizer-approved ICM development data and a source mapping. The [challenge rules](https://pankcc.pinkcc.com/challenge/rules) also specify when participant results may be published. Verify the applicable terms before posting ICM-derived results.


## Commands

```powershell
$python = 'v2/local/nnunet-env/Scripts/python.exe'
& $python -m v2.validate_resenc_external --out v2/local/external-validation-replay
& $python -m v2.validate_resenc_external --out v2/local/external-validation-icm --manifest v2/local/icm-positive.json
```

The runner writes each completed case atomically and resumes from the saved progress in the same directory. It checks fingerprints for the runner, manifests, external file contents, checkpoints and model plans. The summary records completed folds and the final case-level bootstrap. Use the GPU replay log to monitor a running process.

## Transfer boundary research candidate

Add `--include-transfer` to evaluate the frozen epoch-50 transfer model and its 3 mm boundary rescue alongside the original comparison. Use a fresh output directory for this protocol. The internal replay compares live transfer masks with the archived masks. It reports boundary scores for MRI spacing and verifies the original scores with the label spacing used in the archived scorer. The two spacings can differ at floating-point precision on aligned scans, which affects voxels exactly 3 mm away. Independent inference always uses MRI spacing. Report patient-bootstrap Dice differences against the gate, missed tumors and matched HD95 coverage. Keep the 3 mm radius fixed.

```powershell
& $python -m v2.validate_resenc_external --include-transfer --out v2/local/transfer-external-icm --manifest v2/local/icm-positive.json
```
