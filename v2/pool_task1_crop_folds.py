"""Compare paired full-volume and crop-trained out-of-fold Task 1 predictions."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median

import numpy as np
import SimpleITK as sitk

from v2.data_audit import load_split, patient
from v2.metrics import summarize


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_fold(local, backups, fold, crop):
    name = f"nnunet-{'crop' if crop else ''}fold{fold}"
    workspace = local / name
    prefix = "Experiment directory: "
    launch = next(line for line in (workspace / f"fold{fold}.log").read_text().splitlines()
                  if line.startswith(prefix))
    run = Path(launch.removeprefix(prefix))
    best = read(run / "best.json")
    records = [json.loads(line) for line in (run / "epochs.jsonl").read_text().splitlines()]
    completion = read(run / "completion.json")
    if (best["epoch"] != 50 or completion["epochs"] != 50 or not best["final_only"]
            or [row["epoch"] for row in records] != list(range(1, 51))
            or sum("summary" in row for row in records) != 1):
        raise ValueError(f"Nonstandard run in {name}")

    original = local / "task1-folds" / f"fold-{fold}.json"
    manifest = workspace / "crop_split.json" if crop else original
    if digest(manifest) != best["split"]["split_sha256"]:
        raise ValueError(f"Manifest mismatch in {name}")
    if crop and read(manifest)["source_fold_sha256"] != digest(original):
        raise ValueError(f"Source manifest mismatch in {name}")

    for split in ("train", "val"):
        original_rows = load_split(1, split, manifest=original)
        candidate_rows = load_split(1, split, manifest=manifest)
        if {Path(row["label"]).stem for row in original_rows} != {
                Path(row["label"]).stem for row in candidate_rows}:
            raise ValueError(f"Case mismatch in {name} {split}")
    seen = {patient(row["image"]) for row in load_split(1, "train", manifest=original)}
    held = {Path(row["label"]).stem: row for row in load_split(1, "val", manifest=original)}
    if seen & {patient(row["image"]) for row in held.values()}:
        raise ValueError(f"Case-proxy leakage in {name}")

    cases = {row["case"]: row for row in best["cases"]}
    if cases.keys() != held.keys() or len(cases) != len(best["cases"]):
        raise ValueError(f"Prediction coverage mismatch in {name}")
    for case_id, row in held.items():
        label = sitk.ReadImage(row["label"])
        mask = sitk.ReadImage(str(run / "best-at-epoch-50" / f"{case_id}.mha"))
        if not label.IsSameImageGeometryAs(mask):
            raise ValueError(f"Native-grid mismatch in {name}")

    checkpoint = Path(best["checkpoint"])
    archive = backups / f"nnunet-task1-{'crop' if crop else ''}fold{fold}-epoch50"
    saved_hash = digest(archive / checkpoint.name)
    if digest(checkpoint) != saved_hash or (archive / "checkpoint.sha256").read_text().strip().lower() != saved_hash:
        raise ValueError(f"Checkpoint backup mismatch in {name}")
    for name in ("plans.json", "dataset.json"):
        if digest(archive / name) != digest(checkpoint.parent.parent / name):
            raise ValueError(f"Metadata backup mismatch for {checkpoint}")
    with (workspace / f"fold{fold}-gpu.csv").open(encoding="utf-8-sig", newline="") as file:
        gpu = list(csv.DictReader(file))
    return (cases, completion["elapsed_seconds"], best["validation_seconds"],
            max(float(row["temperature_c"]) for row in gpu),
            max(int(row["vram_mib"]) for row in gpu))


def load_pairs(local, backups):
    before, after = {}, {}
    stats = []
    for fold in range(5):
        base = read_fold(local, backups, fold, False)
        crop = read_fold(local, backups, fold, True)
        if base[0].keys() != crop[0].keys() or before.keys() & base[0].keys():
            raise ValueError(f"Unexpected paired coverage in fold {fold}")
        before.update(base[0])
        after.update(crop[0])
        stats.append((base, crop))

    audited = {Path(row["label"]).stem for split in ("train", "val") for row in load_split(1, split)}
    if len(before) != 92 or before.keys() != after.keys() or before.keys() != audited:
        raise ValueError("Expected 92 distinct, audited, paired scans")
    incumbent = read(local / "nnunet-pilot" / "experiment-100-k2icgo4s" / "best.json")
    incumbent_checkpoint = Path(incumbent["checkpoint"])
    incumbent_backup = Path((local / "nnunet-pilot" / "experiment-100-k2icgo4s" /
                             "backup-path.txt").read_text().strip())
    if digest(incumbent_checkpoint) != digest(incumbent_backup / incumbent_checkpoint.name):
        raise ValueError("Development checkpoint backup mismatch")
    return before, after, stats, incumbent


def pool(local, backups, out):
    before, after, stats, incumbent = load_pairs(local, backups)

    a, b = summarize(list(before.values())), summarize(list(after.values()))
    miss_a = {case for case, row in before.items() if row["dice"] == 0}
    miss_b = {case for case, row in after.items() if row["dice"] == 0}
    common = [case for case in before if before[case]["hd95_mm"] is not None
              and after[case]["hd95_mm"] is not None]
    deltas = np.asarray([after[case]["dice"] - before[case]["dice"] for case in before])
    rng = np.random.default_rng(42)
    ci = np.quantile(rng.choice(deltas, (10000, len(deltas)), replace=True).mean(axis=1), [0.025, 0.975])
    base_seconds = sum(base[2] for base, _ in stats)
    crop_seconds = sum(crop[2] for _, crop in stats)
    text = f"""# Pooled Task 1 crop-training comparison

Both nnU-Net pipelines used 50 fixed training epochs per fold with training-only planning. Each of 92 audited scans appeared once out of fold in each pipeline. Crop training used training reference pancreas boxes. Held-out crop placement used predictions from the corresponding frozen full-volume model. Segmentations were scored on the original MRI grids. Case sets, split fingerprints, ten fold checkpoint backups and the original development checkpoint backup passed verification.

| Pooled metric across 92 scans | Full-volume nnU-Net | Crop-trained nnU-Net |
| --- | ---: | ---: |
| Mean tumor Dice | {a['dice']:.5f} | {b['dice']:.5f} |
| Median tumor Dice | {median(r['dice'] for r in before.values()):.5f} | {median(r['dice'] for r in after.values()):.5f} |
| Zero-overlap scans | {len(miss_a)}/92 | {len(miss_b)}/92 |
| Empty tumor masks | {a['empty_predictions']}/92 | {b['empty_predictions']}/92 |
| Mean 5 mm Surface Dice | {a['surface_dice_5mm']:.5f} | {b['surface_dice_5mm']:.5f} |
| Mean HD95 (mm) | {a['hd95_mm']:.2f} | {b['hd95_mm']:.2f} |
| Scans with finite distances | {a['finite_distance_cases']}/92 | {b['finite_distance_cases']}/92 |
| Mean HD95 on the same {len(common)} finite-distance scans (mm) | {mean(before[case]['hd95_mm'] for case in common):.2f} | {mean(after[case]['hd95_mm'] for case in common):.2f} |
| Tumor volume RMSE (mL) | {a['volume_rmse_ml']:.2f} | {b['volume_rmse_ml']:.2f} |
| Training plus final scored pass after setup (min) | {sum(base[1] for base, _ in stats)/60:.2f} | {sum(crop[1] for _, crop in stats)/60:.2f} |
| Final scoring and mask export for all scans (s) | {base_seconds:.2f} | {crop_seconds:.2f} added after the full-volume pass |
| Peak sampled GPU temperature (°C) | {max(base[3] for base, _ in stats):.2f} | {max(crop[3] for _, crop in stats):.2f} |
| Peak sampled GPU device memory (MiB) | {max(base[4] for base, _ in stats)} | {max(crop[4] for _, crop in stats)} |

Crop training changed mean paired Dice by **{100*deltas.mean():+.2f} percentage points**. Dice rose on {int((deltas > 0).sum())} scans, fell on {int((deltas < 0).sum())}, and was tied on {int((deltas == 0).sum())}. It recovered **{len(miss_a - miss_b)}** previous misses and introduced **{len(miss_b - miss_a)}** new ones. A descriptive paired bootstrap on these fixed out-of-fold predictions gave a 95% interval of **{100*ci[0]:+.2f} to {100*ci[1]:+.2f} percentage points** for the mean change. The interval does not account for shared training sets or training variation across new model fits.

The crop pipeline needs a full-volume localization pass. Adding the measured full-volume scored pass and the crop scored pass gives approximately **{base_seconds + crop_seconds:.2f} seconds** over all 92 scans, with separate scoring and export in both measurements. This is a sum of measured phases, not a fresh end-to-end latency benchmark.

This comparison is internal, and the dataset helped inform the model design. The original {incumbent['summary']['dice']:.5f} development score is based on a different 19-scan comparison and remains backed up. More discussion and individual fold tradeoffs are in [the paired fold reports](TASK1_CROP_RESULTS.md).
"""
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("v2/TASK1_CROP_POOLED_RESULTS.md"))
    args = parser.parse_args()
    pool(Path("v2/local"), Path("../Panther-backup-20261222-190947"), args.out)
