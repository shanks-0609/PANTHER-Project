"""Aggregate the matched, fixed-budget Residual Encoder evaluation."""
import csv
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

from v2.data_audit import load_split, patient
from v2.metrics import summarize
from v2.pool_task1_crop_folds import digest, read, read_fold
from v2.score_additive_tumor_rescue import experiment


def load_resenc_pairs():
    local = Path("v2/local")
    backups = Path("../Panther-backup-20261222-190947")
    full, resenc, folds = {}, {}, []
    for fold in range(5):
        baseline = read_fold(local, backups, fold, False)
        workspace = local / f"nnunet-resenc-fold{fold}"
        current = experiment(workspace, fold)
        report = read(current / "best.json")
        manifest = local / "task1-folds" / f"fold-{fold}.json"
        history = [json.loads(line) for line in (current / "epochs.jsonl").read_text().splitlines()]
        if (report["epoch"] != 50 or read(current / "completion.json")["epochs"] != 50
                or not report["final_only"] or report["completed_before"] != 0
                or [row["epoch"] for row in history] != list(range(1, 51))
                or sum("summary" in row for row in history) != 1
                or digest(manifest) != report["split"]["split_sha256"]):
            raise ValueError(f"Protocol mismatch on fold {fold}")
        ck = Path(report["checkpoint"])
        archive = backups / f"nnunet-resenc-m-5gb-fold{fold}-epoch50"
        if digest(ck) != digest(archive / ck.name):
            raise ValueError(f"Backup mismatch on fold {fold}")
        for filename in ("plans.json", "dataset.json"):
            if digest(ck.parent.parent / filename) != digest(archive / filename):
                raise ValueError(f"Metadata mismatch on fold {fold}")
        plans = read(archive / "plans.json")["configurations"]["3d_fullres"]
        if not plans["architecture"]["network_class_name"].endswith(".ResidualEncoderUNet"):
            raise ValueError(f"Unexpected model in fold {fold}")
        held = load_split(1, "val", manifest=manifest)
        train = load_split(1, "train", manifest=manifest)
        if {patient(row["image"]) for row in held} & {patient(row["image"]) for row in train}:
            raise ValueError(f"Group overlap in fold {fold}")
        proposed = {row["case"]: row for row in report["cases"]}
        if (len(proposed) != len(report["cases"]) or proposed.keys() != baseline[0].keys()
                or proposed.keys() != {Path(row["label"]).stem for row in held} or full.keys() & proposed.keys()):
            raise ValueError(f"Paired coverage mismatch on fold {fold}")
        full.update(baseline[0])
        resenc.update(proposed)
        with (workspace / f"fold{fold}-gpu.csv").open(newline="", encoding="utf-8-sig") as stream:
            gpu = list(csv.DictReader(stream))
        folds.append((baseline, read(current / "completion.json")["elapsed_seconds"],
                      report["validation_seconds"], max(float(row["temperature_c"]) for row in gpu),
                      max(int(row["vram_mib"]) for row in gpu)))
    audited = {Path(row["label"]).stem for split in ("train", "val") for row in load_split(1, split)}
    if len(full) != 92 or full.keys() != resenc.keys() or full.keys() != audited:
        raise ValueError("Expected 92 audited paired scans")
    return full, resenc, folds


def run():
    full, resenc, folds = load_resenc_pairs()
    a, b = (summarize(list(rows.values())) for rows in (full, resenc))
    missed_a, missed_b = ({key for key, row in rows.items() if row["dice"] == 0} for rows in (full, resenc))
    finite = [key for key in full if full[key]["hd95_mm"] is not None and resenc[key]["hd95_mm"] is not None]
    delta = np.array([resenc[key]["dice"] - full[key]["dice"] for key in full])
    draws = np.random.default_rng(42).choice(delta, (10000, len(delta)), replace=True).mean(axis=1)
    lower, upper = np.quantile(draws, [.025, .975])
    text = f"""# Pooled Task 1 Residual Encoder comparison

Both models trained from scratch for 50 fixed epochs on each of the five frozen patient-proxy folds, using training-only planning and native-grid validation once per fold at epoch 50. The paired set covers 92 distinct scans. Fold manifests, case separation, both model families' checkpoint backups and their saved plans were verified. The residual encoder uses the ResEnc M planner with a 5 GB target and a different patch configuration from standard nnU-Net.

| Pooled metric | Standard nnU-Net | ResEnc M |
| --- | ---: | ---: |
| Mean tumor Dice | {a['dice']:.5f} | {b['dice']:.5f} |
| Median tumor Dice | {median(row['dice'] for row in full.values()):.5f} | {median(row['dice'] for row in resenc.values()):.5f} |
| Missed tumors with zero overlap | {len(missed_a)}/92 | {len(missed_b)}/92 |
| Empty predictions | {a['empty_predictions']} | {b['empty_predictions']} |
| Mean 5 mm Surface Dice | {a['surface_dice_5mm']:.5f} | {b['surface_dice_5mm']:.5f} |
| Mean HD95 (mm) | {a['hd95_mm']:.2f} | {b['hd95_mm']:.2f} |
| Scans with finite distances | {a['finite_distance_cases']}/92 | {b['finite_distance_cases']}/92 |
| Mean HD95 on the same {len(finite)} scorable scans (mm) | {mean(full[k]['hd95_mm'] for k in finite):.2f} | {mean(resenc[k]['hd95_mm'] for k in finite):.2f} |
| Volume RMSE (mL) | {a['volume_rmse_ml']:.2f} | {b['volume_rmse_ml']:.2f} |
| Total training and final scoring after setup (min) | {sum(row[0][1] for row in folds) / 60:.2f} | {sum(row[1] for row in folds) / 60:.2f} |
| Total final scoring and mask export (s) | {sum(row[0][2] for row in folds):.2f} | {sum(row[2] for row in folds):.2f} |
| Peak sampled temperature (°C) | {max(row[0][3] for row in folds):.2f} | {max(row[3] for row in folds):.2f} |
| Peak sampled device memory (MiB) | {max(row[0][4] for row in folds)} | {max(row[4] for row in folds)} |

Mean paired Dice changed by **{100 * delta.mean():+.2f} percentage points**. Dice improved on {np.count_nonzero(delta > 0)} scans, declined on {np.count_nonzero(delta < 0)} and was unchanged on {np.count_nonzero(delta == 0)}. ResEnc recovered **{len(missed_a - missed_b)}** previously missed scans and introduced **{len(missed_b - missed_a)}** new misses. The descriptive 95% paired bootstrap interval was **{100 * lower:+.2f} to {100 * upper:+.2f} percentage points**. It conditions on these trained folds and does not measure retraining or independent-cohort uncertainty.

Keep the existing empty-mask fallback as the research demo default. This experiment compares two full-volume models. The crop-trained and fallback results are available separately on the same development dataset. ResEnc is a candidate for independent testing alongside the current configuration, with the different resource and error tradeoffs documented. See [the individual ResEnc fold reports](TASK1_RESENC_PILOT_RESULTS.md).
"""
    Path("v2/TASK1_RESENC_POOLED_RESULTS.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    run()
