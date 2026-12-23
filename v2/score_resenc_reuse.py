"""Compare ResEnc fallback and union using the saved out-of-fold masks."""
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from v2.data_audit import load_split
from v2.metrics import summarize
from v2.pool_resenc_folds import load_resenc_pairs
from v2.pool_task1_crop_folds import load_pairs
from v2.score_additive_tumor_rescue import experiment, score


def tumor(run, case, reference):
    result = sitk.ReadImage(str(run / "best-at-epoch-50" / f"{case}.mha"))
    if not result.IsSameImageGeometryAs(reference):
        raise ValueError("Native grid mismatch")
    return sitk.GetArrayFromImage(result) == 1


def evaluate():
    local = Path("v2/local")
    full, crop, _, _ = load_pairs(local, Path("../Panther-backup-20261222-190947"))
    full_ref, resenc, _ = load_resenc_pairs()
    if full != full_ref or crop.keys() != resenc.keys():
        raise ValueError("Paired case coverage or standard scores differ")
    default = {key: full[key] if row["empty_prediction"] else row for key, row in crop.items()}
    fallback = {
        key: resenc[key] if crop[key]["empty_prediction"] and not resenc[key]["empty_prediction"] else row
        for key, row in default.items()
    }
    union = {}
    added = []
    for fold in range(5):
        full_run = experiment(local / f"nnunet-fold{fold}", fold)
        crop_run = experiment(local / f"nnunet-cropfold{fold}", fold)
        resenc_run = experiment(local / f"nnunet-resenc-fold{fold}", fold)
        for row in load_split(1, "val", manifest=local / "task1-folds" / f"fold-{fold}.json"):
            key = Path(row["label"]).stem
            if key in union:
                raise ValueError("Duplicate fold case")
            ref = sitk.ReadImage(row["label"])
            truth = sitk.GetArrayViewFromImage(ref) == 1
            base = tumor(full_run if crop[key]["empty_prediction"] else crop_run, key, ref)
            extra = tumor(resenc_run, key, ref)
            spacing = np.asarray(ref.GetSpacing()[::-1])
            union[key] = score(base | extra, truth, spacing)
            added.append(np.count_nonzero(extra & ~base & ~truth) * spacing.prod() / 1000)
    if union.keys() != default.keys():
        raise ValueError("Incomplete union coverage")

    def misses(rows):
        return {key for key, row in rows.items() if row["dice"] == 0}

    joint = misses(full) & misses(crop)
    baseline_misses = misses(default)
    text = """# ResEnc reuse on the same 92 scans

This retrospective comparison reuses native-grid out-of-fold masks and checks both split provenance and model backups. The ResEnc fallback tries ResEnc when the crop is empty and retains the standard full-volume fallback if ResEnc is also empty. The union adds all ResEnc tumor voxels to the current empty-mask fallback.

| Rule | Mean tumor Dice | Zero-overlap scans | New misses vs. default | Empty masks | Mean 5 mm Surface Dice | Mean HD95 (mm) | Finite distances | Original joint misses recovered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
"""
    for name, rows in (("Standard empty-mask fallback", default), ("ResEnc alone", resenc),
                       ("ResEnc first on empty crop", fallback), ("ResEnc union", union)):
        stats = summarize(list(rows.values()))
        missed = misses(rows)
        text += (f"| {name} | {stats['dice']:.5f} | {len(missed)}/92 | {len(missed-baseline_misses)} | "
                 f"{stats['empty_predictions']} | {stats['surface_dice_5mm']:.5f} | {stats['hd95_mm']:.2f} | "
                 f"{stats['finite_distance_cases']}/92 | {len(joint-missed)} |\n")
    if misses(union) - baseline_misses:
        raise ValueError("A union introduced a new miss")
    text += f"""
ResEnc alone overlaps {len(joint - misses(resenc))} of the five scans that both original models missed. The union adds a mean of {np.mean(added):.2f} mL of false-positive tumor volume per scan. Compare the paired errors alongside Dice. This experiment uses the same internal folds and does not validate an inference policy on new patients.
"""
    Path("v2/TASK1_RESENC_REUSE_RESULTS.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    evaluate()
