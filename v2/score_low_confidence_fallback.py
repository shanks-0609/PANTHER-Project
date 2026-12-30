"""Recover crop softmax confidence and evaluate nonempty full-volume fallback."""
import argparse
import os
from pathlib import Path
from statistics import mean, median

import numpy as np
import SimpleITK as sitk
from scipy.spatial import cKDTree

from v2.data_audit import load_split
from v2.metrics import summarize
from v2.pool_task1_crop_folds import load_pairs, read


def collect(local, crop):
    os.environ["nnUNet_compile"] = "false"
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this comparison")
    torch.set_num_threads(2)
    confidence = {}
    for fold in range(5):
        workspace = local / f"nnunet-cropfold{fold}"
        prefix = "Experiment directory: "
        launch = next(line for line in (workspace / f"fold{fold}.log").read_text().splitlines()
                      if line.startswith(prefix))
        run = Path(launch.removeprefix(prefix))
        manifest = workspace / "crop_split.json"
        offsets = read(manifest)["crop_offsets"]
        checkpoint = Path(read(run / "best.json")["checkpoint"])
        predictor = nnUNetPredictor(use_mirroring=False, perform_everything_on_device=False,
                                   allow_tqdm=False, device=torch.device("cuda"))
        predictor.initialize_from_trained_model_folder(str(checkpoint.parent.parent), ("all",),
                                                       checkpoint_name=checkpoint.name)
        reader = predictor.plans_manager.image_reader_writer_class()
        for case in load_split(1, "val", manifest=manifest):
            key = Path(case["label"]).stem
            saved = sitk.ReadImage(str(run / "best-at-epoch-50" / f"{key}.mha"))
            baseline_mask = sitk.GetArrayViewFromImage(saved) == 1
            if bool(baseline_mask.any()) == crop[key]["empty_prediction"]:
                raise ValueError(f"Stored crop metrics and mask differ for {key}")
            if not baseline_mask.any():
                confidence[key] = None
                continue
            data, properties = reader.read_images([case["image"]])
            prediction, probabilities = predictor.predict_single_npy_array(
                data, properties, save_or_return_probabilities=True)
            tumor = prediction == 1
            native = np.zeros(baseline_mask.shape, dtype=bool)
            start = offsets.get(key, [0, 0, 0])[::-1]
            region = tuple(slice(origin, origin + length) for origin, length in zip(start, tumor.shape, strict=True))
            native[region] = tumor
            if not np.array_equal(native, baseline_mask):
                raise ValueError(f"Probability rerun did not reproduce the saved crop tumor mask for {key}")
            value = float(probabilities[1][tumor].mean(dtype=np.float64))
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Invalid tumor confidence for {key}")
            confidence[key] = value
        print(f"Fold {fold}: confidence and mask verification complete", flush=True)
    if confidence.keys() != crop.keys():
        raise ValueError("Missing confidence records")
    return confidence


def audit_misses(local, misses, confidence):
    gaps, volumes = [], []
    for fold in range(5):
        workspace = local / f"nnunet-cropfold{fold}"
        prefix = "Experiment directory: "
        run = Path(next(line for line in (workspace / f"fold{fold}.log").read_text().splitlines()
                        if line.startswith(prefix)).removeprefix(prefix))
        for case in load_split(1, "val", manifest=local / "task1-folds" / f"fold-{fold}.json"):
            key = Path(case["label"]).stem
            if key not in misses:
                continue
            label = sitk.ReadImage(case["label"])
            spacing = np.asarray(label.GetSpacing()[::-1])
            true_voxels = np.argwhere(sitk.GetArrayViewFromImage(label) == 1)
            volumes.append(float(len(true_voxels) * spacing.prod() / 1000))
            if confidence[key] is not None:
                prediction = sitk.ReadImage(str(run / "best-at-epoch-50" / f"{key}.mha"))
                predicted_voxels = np.argwhere(sitk.GetArrayViewFromImage(prediction) == 1)
                distances, _ = cKDTree(true_voxels * spacing).query(predicted_voxels * spacing)
                gaps.append(float(distances.min()))
    return gaps, volumes


def compare(local, backups, out):
    full, crop, _, _ = load_pairs(local, backups)
    confidences = collect(local, crop)
    empty_only = {key: full[key] if row["empty_prediction"] else row for key, row in crop.items()}
    original_misses = {key for key, row in empty_only.items() if row["dice"] == 0}
    gaps, volumes = audit_misses(local, original_misses, confidences)
    recoverable = {key for key in original_misses if full[key]["dice"] > 0}

    def score(threshold):
        switches = {key for key, value in confidences.items()
                    if value is not None and value <= threshold and not full[key]["empty_prediction"]}
        selected = {key: full[key] if key in switches else row for key, row in empty_only.items()}
        misses = {key for key, row in selected.items() if row["dice"] == 0}
        return dict(threshold=threshold, switches=switches, summary=summarize(list(selected.values())),
                    rows=selected, misses=misses, new=misses-original_misses, recovered=original_misses-misses)

    fixed = [score(value) for value in (0, .50, .60, .70, .80, .90, 1)]
    candidates = [fixed[0], *(score(value) for value in sorted({v for v in confidences.values() if v is not None}))]
    best_safe = max((item for item in candidates if not item["new"]),
                    key=lambda item: (item["summary"]["dice"], -len(item["misses"]), -len(item["switches"])))
    best_count = max((item for item in candidates if len(item["misses"]) <= len(original_misses)),
                     key=lambda item: item["summary"]["dice"])
    common = [key for key in full if empty_only[key]["hd95_mm"] is not None
              and best_safe["rows"][key]["hd95_mm"] is not None]
    initial = fixed[0]["summary"]
    best_stats = best_safe["summary"]
    new_full = summarize(list(full.values()))
    optimal_per_case = (sum(max(full[key]["dice"], empty_only[key]["dice"])
                            if confidences[key] is not None else empty_only[key]["dice"] for key in full) / len(full))
    text = f"""# Low-confidence crop fallback

The starting point is the [empty-mask fallback](TASK1_EMPTY_CROP_FALLBACK.md) on 92 matched out-of-fold scans. It missed {len(original_misses)} tumors. Full-volume inference overlapped the annotated tumor on **{len(recoverable)} of these {len(original_misses)}** scans. The remaining {len(original_misses)-len(recoverable)} had zero overlap with both available masks and cannot be recovered by switching between them. The median annotated tumor volume among the missed scans was {median(volumes):.2f} mL. On the {len(gaps)} misses with a nonempty crop tumor mask, the closest predicted tumor voxel was a median {median(gaps):.2f} mm from the annotated tumor.

I used the mean tumor-class softmax probability over voxels labeled tumor in each nonempty crop mask as its confidence score. The probability rerun reproduced the saved tumor voxels exactly for all nonempty crop masks. A low-confidence crop is replaced only if the full-volume mask is nonempty. The existing empty-crop rule remains in effect.

| Switch when confidence is at most | Additional switches | Mean tumor Dice | Zero overlap | Recovered versus empty-only | Newly missed versus empty-only |
| --- | ---: | ---: | ---: | ---: | ---: |
"""
    for item in fixed:
        t = "Empty-only" if item["threshold"] == 0 else f"{item['threshold']:.2f}"
        text += (f"| {t} | {len(item['switches'])} | {item['summary']['dice']:.5f} | "
                 f"{len(item['misses'])} | {len(item['recovered'])} | {len(item['new'])} |\n")
    text += f"""
I also scanned all observed confidence cutoffs. The highest-Dice cutoff with **zero newly missed scans** was **{best_safe['threshold']:.5f}**. Its mean Dice was **{best_stats['dice']:.5f}**, with **{len(best_safe['misses'])}/{len(full)}** missed tumors. It made {len(best_safe['switches'])} additional switches and recovered {len(best_safe['recovered'])} misses.

Allowing changes in which scans were missed while keeping the total at eight or fewer, the best cutoff was **{best_count['threshold']:.5f}**. It scored **{best_count['summary']['dice']:.5f}**, with **{len(best_count['misses'])}** total misses. It recovered **{len(best_count['recovered'])}** previous misses and introduced **{len(best_count['new'])}** newly missed scans.

| Metric | Full-volume | Empty-only fallback | Best cutoff with zero new misses |
| --- | ---: | ---: | ---: |
| Mean tumor Dice | {new_full['dice']:.5f} | {initial['dice']:.5f} | {best_stats['dice']:.5f} |
| Zero-overlap scans | {sum(row['dice'] == 0 for row in full.values())} | {len(original_misses)} | {len(best_safe['misses'])} |
| Empty tumor masks | {new_full['empty_predictions']} | {initial['empty_predictions']} | {best_stats['empty_predictions']} |
| Mean 5 mm Surface Dice | {new_full['surface_dice_5mm']:.5f} | {initial['surface_dice_5mm']:.5f} | {best_stats['surface_dice_5mm']:.5f} |
| Mean HD95 (mm) | {new_full['hd95_mm']:.2f} | {initial['hd95_mm']:.2f} | {best_stats['hd95_mm']:.2f} |
| Mean HD95 on the same {len(common)} finite cases (mm) | — | {mean(empty_only[key]['hd95_mm'] for key in common):.2f} | {mean(best_safe['rows'][key]['hd95_mm'] for key in common):.2f} |

Choosing the better existing mask using the reference annotation on every scan would give mean Dice **{optimal_per_case:.5f}** under the same empty-mask rule. That is an oracle comparison and cannot be used at inference time. Cutoff selection and evaluation used the same internal scans, so the selected cutoff is exploratory. The softmax statistic is a model score. It has not been calibrated on independent data.
"""
    out.write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("v2/TASK1_LOW_CONFIDENCE_FALLBACK.md"))
    args = parser.parse_args()
    compare(Path("v2/local"), Path("../Panther-backup-20261222-190947"), args.out)
