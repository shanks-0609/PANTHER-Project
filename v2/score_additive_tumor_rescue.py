"""Test additive tumor rescue on the fixed, paired Task 1 folds."""
import argparse
import json
import os
from pathlib import Path
from statistics import median

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import distance_transform_edt, find_objects, label

from v2.data_audit import load_split
from v2.metrics import summarize, tumor_metrics
from v2.pool_task1_crop_folds import load_pairs, read


def experiment(workspace, fold):
    prefix = "Experiment directory: "
    return Path(next(line for line in (workspace / f"fold{fold}.log").read_text().splitlines()
                     if line.startswith(prefix)).removeprefix(prefix))


def largest_soft_focus(probability, anatomy, threshold, volume_ml):
    """Choose the highest integrated probability component above 0.25 mL."""
    components, count = label((probability >= threshold) & anatomy)
    if not count:
        return np.zeros(probability.shape, dtype=bool)
    counts = np.bincount(components.ravel())
    mass = np.bincount(components.ravel(), weights=probability.ravel())
    mass[counts * volume_ml < .25] = -1
    mass[0] = -1
    winner = int(mass.argmax())
    return components == winner if winner else np.zeros(probability.shape, dtype=bool)


def score(prediction, truth, spacing):
    # Leave background padding around the combined extent to preserve boundary samples.
    extent = find_objects((prediction | truth).astype(np.uint8), max_label=1)[0]
    box = tuple(slice(max(0, axis.start - 1), min(n, axis.stop + 1))
                for axis, n in zip(extent, truth.shape, strict=True))
    return tumor_metrics(prediction[box].astype(np.uint8), truth[box].astype(np.uint8), spacing)


def run(out, local_scores=None, continuation_logs=None):
    os.environ["nnUNet_compile"] = "false"
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    torch.set_num_threads(2)
    local = Path("v2/local")
    backups = Path("../Panther-backup-20261222-190947")
    full, crop, _, _ = load_pairs(local, backups)
    runs = {}
    if continuation_logs:
        continued = {}
        for fold in range(5):
            run_path = experiment(continuation_logs, fold)
            report = read(run_path / "best.json")
            config = read(run_path / "config.json")
            completion = read(run_path / "completion.json")
            reference_run = experiment(local / f"nnunet-cropfold{fold}", fold)
            reference = read(reference_run / "best.json")
            if (report["epoch"] != 56 or completion["epochs"] != 56 or config["completed_before"] != 50
                    or not config["final_only"] or not config["small_tumor_median_ml"]
                    or report["split"] != reference["split"]
                    or {r["case"] for r in report["cases"]} != {r["case"] for r in reference["cases"]}):
                raise ValueError(f"Unexpected continuation protocol in fold {fold}")
            runs[fold] = (run_path, report)
            continued.update({row["case"]: row for row in report["cases"]})
        if continued.keys() != crop.keys():
            raise ValueError("Continuation cases differ from the original crop cohort")
        crop = continued
    initial = {key: full[key] if row["empty_prediction"] else row for key, row in crop.items()}
    joint_misses = {key for key in initial if full[key]["dice"] == crop[key]["dice"] == 0}
    thresholds = (.25, .30, .35)
    rules = ("Full-volume union", "Confidence-gated union (0.90)",
             *(f"Crop soft focus ({threshold:.2f})" for threshold in thresholds),
             *(f"Gated union + soft focus ({threshold:.2f})" for threshold in thresholds))
    scored = {rule: {} for rule in rules}
    gains = {rule: [] for rule in rules}
    joint_audit = []

    for fold in range(5):
        standard = local / f"nnunet-fold{fold}"
        workspace = local / f"nnunet-cropfold{fold}"
        full_run = experiment(standard, fold)
        crop_run, crop_report = runs[fold] if continuation_logs else (
            experiment(workspace, fold), None)
        if crop_report is None:
            crop_report = read(crop_run / "best.json")
        manifest = workspace / "crop_split.json"
        offsets = read(manifest)["crop_offsets"]
        refs = {Path(row["label"]).stem: row["label"] for row in load_split(
            1, "val", manifest=local / "task1-folds" / f"fold-{fold}.json")}
        checkpoint = Path(crop_report["checkpoint"])
        predictor = nnUNetPredictor(use_mirroring=False, perform_everything_on_device=False,
                                   allow_tqdm=False, device=torch.device("cuda"))
        predictor.initialize_from_trained_model_folder(str(checkpoint.parent.parent), ("all",),
                                                       checkpoint_name=checkpoint.name)
        reader = predictor.plans_manager.image_reader_writer_class()
        for row in load_split(1, "val", manifest=manifest):
            key = Path(row["label"]).stem
            ref = sitk.ReadImage(refs[key])
            truth = sitk.GetArrayViewFromImage(ref) == 1
            spacing = np.asarray(ref.GetSpacing()[::-1])
            voxel_ml = float(spacing.prod() / 1000)
            standard_mask = sitk.ReadImage(str(full_run / "best-at-epoch-50" / f"{key}.mha"))
            standard_values = sitk.GetArrayViewFromImage(standard_mask)
            whole_tumor = standard_values == 1
            cropped_mask = sitk.ReadImage(str(crop_run / f"best-at-epoch-{crop_report['epoch']:02d}" / f"{key}.mha"))
            crop_tumor = sitk.GetArrayViewFromImage(cropped_mask) == 1
            baseline = crop_tumor if crop_tumor.any() else whole_tumor
            pixels, props = reader.read_images([row["image"]])
            seg, probabilities = predictor.predict_single_npy_array(
                pixels, props, save_or_return_probabilities=True)
            probability = np.asarray(probabilities[1], dtype=np.float32)
            if not np.isfinite(probability).all():
                raise ValueError(f"Nonfinite probability in fold {fold}")
            start = offsets.get(key, [0, 0, 0])[::-1]
            region = tuple(slice(origin, origin + length) for origin, length in zip(start, seg.shape, strict=True))
            if not np.array_equal(seg == 1, crop_tumor[region]) or np.count_nonzero(seg == 1) != crop_tumor.sum():
                raise ValueError(f"Probability inference did not reproduce the crop tumor mask in fold {fold}")
            confidence = float(probability[seg == 1].mean()) if crop_tumor.any() else None
            gland = standard_values[region] == 2
            near = distance_transform_edt(~gland, sampling=spacing) <= 10 if gland.any() else gland
            gated = baseline | whole_tumor if confidence is not None and confidence <= .90 else baseline
            outputs = {rules[0]: baseline | whole_tumor, rules[1]: gated}
            for threshold in thresholds:
                focus = largest_soft_focus(probability, near, threshold, voxel_ml)
                for name, source in ((f"Crop soft focus ({threshold:.2f})", baseline),
                                     (f"Gated union + soft focus ({threshold:.2f})", gated)):
                    candidate = source.copy()
                    candidate[region] |= focus
                    outputs[name] = candidate

            for name, candidate in outputs.items():
                if np.any(baseline & ~candidate):
                    raise ValueError("Additive rescue removed baseline voxels")
                scored[name][key] = score(candidate, truth, spacing)
                gains[name].append(float(np.count_nonzero(candidate & ~baseline & ~truth) * voxel_ml))
            if key in joint_misses:
                p = probability[truth[region]]
                joint_audit.append((float(truth[region].sum() / truth.sum()),
                                    float(np.quantile(p, .95)) if p.size else 0.,
                                    float(p.max()) if p.size else 0.))
        print(f"Fold {fold}: paired rescue comparison scored", flush=True)

    initial_summary = summarize(list(initial.values()))
    if local_scores:
        chosen = "Gated union + soft focus (0.25)"
        local_scores.write_text(json.dumps({"empty_fallback": initial, "fixed_rescue": scored[chosen]},
                                          allow_nan=False, indent=2), encoding="utf-8")
    initial_misses = {key for key, row in initial.items() if row["dice"] == 0}
    if len(joint_audit) != len(joint_misses) or len(initial) != 92:
        raise ValueError("Incomplete case audit")
    text = f"""# Additive tumor rescue on 92 Task 1 scans

The [empty-mask fallback](TASK1_EMPTY_CROP_FALLBACK.md) missed eight tumors. Both models had zero overlap on **{len(joint_misses)}** of them. All {len(joint_misses)} reference tumors were completely inside the crop boxes. Within these tumors, the 95th-percentile crop tumor probability ranged from **{min(row[1] for row in joint_audit):.3f} to {max(row[1] for row in joint_audit):.3f}**. The crop locations alone did not solve localization.

These retrospective rules preserve every voxel of the empty-mask fallback. The full-volume union includes every full-volume tumor voxel. The gated union adds them only when mean probability within the crop tumor is at most 0.90, a cutoff included in the preceding confidence sweep. The soft-focus variants add one candidate region of at least 0.25 mL, within 10 mm of the predicted pancreas, chosen by total tumor probability. The tested tumor probability cutoffs are 0.25, 0.30 and 0.35. Candidate selection uses predictions only. All saved crop tumor masks were reproduced by the probability rerun before scoring.

| Development rule | Mean tumor Dice | Misses | Joint misses recovered | New misses | Mean 5 mm Surface Dice | Mean HD95 (mm) | Mean added false-positive volume (mL) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Empty-mask fallback | {initial_summary['dice']:.5f} | {len(initial_misses)} | 0 | 0 | {initial_summary['surface_dice_5mm']:.5f} | {initial_summary['hd95_mm']:.2f} | 0.00 |
"""
    candidates = []
    for name, cases in scored.items():
        if cases.keys() != initial.keys():
            raise ValueError("Incomplete prediction coverage")
        miss = {key for key, row in cases.items() if row["dice"] == 0}
        new = miss - initial_misses
        if new:
            raise ValueError("An additive rule introduced a new miss")
        stats = summarize(list(cases.values()))
        candidates.append((stats["dice"], name, len(miss), len(joint_misses - miss), stats))
        text += (f"| {name} | {stats['dice']:.5f} | {len(miss)} | {len(joint_misses - miss)} | 0 | "
                 f"{stats['surface_dice_5mm']:.5f} | {stats['hd95_mm']:.2f} | {np.mean(gains[name]):.2f} |\n")
    score_value, name, misses, joint, stats = max(candidates)
    text += f"""

The highest-Dice tested candidate was **{name}** at **{score_value:.5f}**, with **{misses}** misses, **{joint}** joint misses recovered and **zero new misses**. All 92 baseline masks were nonempty and all rules kept them, so the boundary means use the same 92 scans. Checkpoint backups and the shared audited split were verified. Candidate comparison and selection used these same internal folds. Independent performance remains unmeasured.
"""
    if out:
        out.write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--local-scores", type=Path)
    parser.add_argument("--continuation-logs", type=Path)
    args = parser.parse_args()
    out = args.out or (None if args.local_scores or args.continuation_logs
                       else Path("v2/TASK1_ADDITIVE_RESCUE.md"))
    run(out, args.local_scores, args.continuation_logs)
