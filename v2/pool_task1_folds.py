"""Validate and aggregate the five fixed Task 1 nnU-Net folds."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np
import SimpleITK as sitk
from scipy.spatial import cKDTree

from v2.data_audit import load_split, patient
from v2.metrics import summarize


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def pool(local, backup_root, destination):
    patients = set()
    pooled = []
    fold_rows = []
    missed_volume = []
    found_volume = []
    missed_gaps = []
    audited = {Path(row["label"]).stem for split in ("train", "val") for row in load_split(1, split)}
    for fold in range(5):
        workspace = local / f"nnunet-fold{fold}"
        launch = next(line for line in (workspace / f"fold{fold}.log").read_text().splitlines()
                      if line.startswith("Experiment directory: "))
        run = Path(launch.removeprefix("Experiment directory: "))
        best = read(run / "best.json")
        completion = read(run / "completion.json")
        history = [json.loads(line) for line in (run / "epochs.jsonl").read_text().splitlines()]
        if (not best["final_only"] or best["epoch"] != 50 or completion["epochs"] != 50
                or list(range(1, 51)) != [row["epoch"] for row in history]
                or sum("summary" in row for row in history) != 1):
            raise ValueError(f"Fold {fold} had a different training or evaluation budget")
        manifest = local / "task1-folds" / f"fold-{fold}.json"
        if digest(manifest) != best["split"]["split_sha256"]:
            raise ValueError(f"Manifest mismatch for fold {fold}")
        held_rows = {Path(row["label"]).stem: row for row in load_split(1, "val", manifest=manifest)}
        trained = {patient(row["image"]) for row in load_split(1, "train", manifest=manifest)}
        held = {patient(row["image"]) for row in held_rows.values()}
        cases = best["cases"]
        if (patients & held or trained & held or len(held) != len(cases)
                or set(held_rows) != {row["case"] for row in cases}):
            raise ValueError(f"Unexpected case coverage for fold {fold}")
        patients.update(held)
        checkpoint = Path(best["checkpoint"])
        backup = backup_root / f"nnunet-task1-fold{fold}-epoch50" / checkpoint.name
        if digest(checkpoint) != digest(backup):
            raise ValueError(f"Checkpoint backup mismatch for fold {fold}")
        with (workspace / f"fold{fold}-gpu.csv").open(newline="", encoding="utf-8-sig") as stream:
            telemetry = list(csv.DictReader(stream))
        fold_rows.append((fold, summarize(cases), median(row["dice"] for row in cases),
                          sum(row["dice"] == 0 for row in cases), completion["elapsed_seconds"],
                          max(float(row["temperature_c"]) for row in telemetry),
                          max(float(row["vram_mib"]) for row in telemetry)))
        pooled.extend(cases)

        for row in cases:
            reference = sitk.ReadImage(held_rows[row["case"]]["label"])
            truth = sitk.GetArrayViewFromImage(reference) == 1
            spacing = np.asarray(reference.GetSpacing()[::-1])
            ml = np.count_nonzero(truth) * spacing.prod() / 1000
            if row["dice"] > 0:
                found_volume.append(float(ml))
                continue
            missed_volume.append(float(ml))
            if row["empty_prediction"]:
                continue
            prediction = sitk.ReadImage(str(run / "best-at-epoch-50" / f"{row['case']}.mha"))
            if not reference.IsSameImageGeometryAs(prediction):
                raise ValueError(f"Prediction grid mismatch in fold {fold}")
            predicted = np.argwhere(sitk.GetArrayViewFromImage(prediction) == 1)
            distances, _ = cKDTree(np.argwhere(truth) * spacing).query(predicted * spacing)
            missed_gaps.append(float(distances.min()))

    if len(pooled) != len(patients) or len(pooled) != 92 or {row["case"] for row in pooled} != audited:
        raise ValueError("The pooled set must contain all 92 audited cases exactly once")
    summary = summarize(pooled)
    dice = np.asarray([row["dice"] for row in pooled])
    interval = np.quantile(np.random.default_rng(42).choice(dice, (10000, len(dice)), replace=True).mean(axis=1),
                           [0.025, 0.975])
    text = """# Pooled Task 1 grouped evaluation

The standard 3D nnU-Net ran from scratch for 50 fixed epochs in each of five case-proxy folds. Preprocessing and planning used the training portion of each fold. Each held-out scan was scored once, using the fixed epoch-50 checkpoint. The pooled set covers all 92 audited scans exactly once. All five checkpoint backups matched by SHA-256.

| Fold | Scans | Mean Dice | Median Dice | Zero overlap | Empty | 5 mm Surface Dice | Mean HD95 (mm) | Finite distances | Train + score (min) | Peak sampled GPU (°C) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
"""
    for fold, s, med, misses, elapsed, peak, _ in fold_rows:
        text += (f"| {fold} | {s['cases']} | {s['dice']:.5f} | {med:.5f} | {misses} | "
                 f"{s['empty_predictions']} | {s['surface_dice_5mm']:.5f} | {s['hd95_mm']:.2f} | "
                 f"{s['finite_distance_cases']} | {elapsed/60:.2f} | {peak:.2f} |\n")
    text += (f"| **Pooled** | **92** | **{summary['dice']:.5f}** | **{median(dice):.5f}** | **{int((dice == 0).sum())}** | "
             f"**{summary['empty_predictions']}** | **{summary['surface_dice_5mm']:.5f}** | **{summary['hd95_mm']:.2f}** | "
             f"**{summary['finite_distance_cases']}** | {sum(row[4] for row in fold_rows)/60:.2f} total | "
             f"{max(row[5] for row in fold_rows):.2f} max |\n")
    text += f"""
Pooled Dice was computed over the 92 per-scan values. A descriptive bootstrap of these fixed out-of-fold scores gave a 95% interval of **{interval[0]:.3f}–{interval[1]:.3f}**. It does not account for training variation or shared training data among folds. The median reference tumor volume was **{median(missed_volume):.2f} mL** on zero-overlap scans and **{median(found_volume):.2f} mL** on scans with overlap. Among the {len(missed_gaps)} zero-overlap scans that still had a nonempty prediction, the median distance from the closest predicted tumor voxel to the reference tumor was **{median(missed_gaps):.2f} mm**.

Boundary means exclude empty surfaces and are accompanied by the finite-case count. Peak sampled device memory was {max(row[6] for row in fold_rows):.0f} MiB. Times exclude planning and preprocessing setup.

This is fixed-budget internal cross-validation. Earlier experiments on the same dataset informed the recipe. Its pooled result uses a different evaluation design from the **0.47302** development checkpoint, which remains preserved. Neither result estimates performance on an independent test set.

The predominant observable failure on zero-overlap scans is a nonempty mask placed away from the tumor. Another short continuation or a postprocessing filter cannot directly add overlap where the model predicts none. A separately validated localization or transfer-learning experiment is a better next comparison. The [PANTHER winning implementation](https://github.com/MIC-DKFZ/panther) provides a reference for transfer learning, though its external pretraining data and ensemble differ from this project's setup.
"""
    destination.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, default=Path("v2/local"))
    parser.add_argument("--backups", type=Path, default=Path("../Panther-backup-20261222-190947"))
    parser.add_argument("--out", type=Path, default=Path("v2/TASK1_POOLED_RESULTS.md"))
    args = parser.parse_args()
    pool(args.local, args.backups, args.out)
