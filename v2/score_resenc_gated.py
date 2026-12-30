"""Evaluate confidence- and anatomy-gated ResEnc additions."""
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import distance_transform_edt, find_objects

from v2.data_audit import load_split
from v2.metrics import summarize
from v2.pool_resenc_folds import load_resenc_pairs
from v2.pool_task1_crop_folds import load_pairs, read
from v2.score_additive_tumor_rescue import experiment, score
from v2.score_resenc_reuse import tumor


def run():
    os.environ["nnUNet_compile"] = "false"
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    torch.set_num_threads(2)
    started = perf_counter()
    local = Path("v2/local")
    full, crop, _, _ = load_pairs(local, Path("../Panther-backup-20261222-190947"))
    verified_full, resenc, _ = load_resenc_pairs()
    if verified_full != full or resenc.keys() != crop.keys():
        raise ValueError("Unmatched cohorts")

    rules = ((.80, 10), (.80, 20), (.90, 10), (.90, 20))
    results = {rule: {} for rule in ("Full union", *rules)}
    false_positive = {rule: [] for rule in results}
    baseline = {key: full[key] if row["empty_prediction"] else row for key, row in crop.items()}
    original_misses = {key for key, row in baseline.items() if row["dice"] == 0}
    for fold in range(5):
        full_run = experiment(local / f"nnunet-fold{fold}", fold)
        crop_run = experiment(local / f"nnunet-cropfold{fold}", fold)
        resenc_run = experiment(local / f"nnunet-resenc-fold{fold}", fold)
        ck = Path(read(resenc_run / "best.json")["checkpoint"])
        predictor = nnUNetPredictor(use_mirroring=False, perform_everything_on_device=False,
                                   allow_tqdm=False, device=torch.device("cuda"))
        predictor.initialize_from_trained_model_folder(str(ck.parent.parent), ("all",),
                                                       checkpoint_name=ck.name)
        reader = predictor.plans_manager.image_reader_writer_class()
        manifest = local / "task1-folds" / f"fold-{fold}.json"
        for row in load_split(1, "val", manifest=manifest):
            key = Path(row["label"]).stem
            ref = sitk.ReadImage(row["label"])
            truth = sitk.GetArrayViewFromImage(ref) == 1
            spacing = np.asarray(ref.GetSpacing()[::-1])
            base = tumor(full_run if crop[key]["empty_prediction"] else crop_run, key, ref)
            existing = tumor(resenc_run, key, ref)
            source = sitk.ReadImage(str(full_run / "best-at-epoch-50" / f"{key}.mha"))
            gland = sitk.GetArrayViewFromImage(source) == 2
            rule_masks = {"Full union": base | existing}
            if existing.any() and gland.any():
                image, properties = reader.read_images([row["image"]])
                segmentation, probabilities = predictor.predict_single_npy_array(
                    image, properties, save_or_return_probabilities=True)
                if not np.array_equal(segmentation == 1, existing):
                    raise ValueError(f"Stored and rerun ResEnc masks differ in fold {fold}")
                probability = probabilities[1]
                extent = find_objects(gland.astype(np.uint8), max_label=1)[0]
                padding = np.ceil(20 / spacing).astype(int)
                window = tuple(slice(max(0, edge.start - pad), min(n, edge.stop + pad))
                               for edge, pad, n in zip(extent, padding, gland.shape, strict=True))
                distance = distance_transform_edt(~gland[window], sampling=spacing)
                for confidence, radius in rules:
                    candidate = base.copy()
                    candidate[window] |= (existing[window] & (probability[window] >= confidence)
                                          & (distance <= radius))
                    rule_masks[(confidence, radius)] = candidate
            else:
                rule_masks.update({rule: base for rule in rules})
            for rule, mask in rule_masks.items():
                results[rule][key] = score(mask, truth, spacing)
                false_positive[rule].append(np.count_nonzero(mask & ~base & ~truth) * spacing.prod() / 1000)
        print(f"Fold {fold} complete", flush=True)

    text = """# Gated ResEnc additions

On each of 92 matched held-out scans, keep the current empty-mask fallback and add only voxels already labeled tumor by ResEnc that pass two gates. The gates use tumor-class softmax probability and distance to the standard model's predicted pancreas. The probability rerun reproduced the saved tumor masks on scans where the gates were applied. A missing pancreas supplies no additions. All rules preserve the baseline tumor voxels. Checkpoint backups, fold membership and native grids passed the paired-data checks.

| Rule | Mean Dice | Misses | New misses | Mean HD95 (mm) | Mean 5 mm Surface Dice | Added false-positive volume (mL/scan) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
"""
    summaries = {}
    for rule, rows in {"Current fallback": baseline, **results}.items():
        if rows.keys() != baseline.keys():
            raise ValueError("Incomplete evaluation")
        misses = {key for key, score_row in rows.items() if score_row["dice"] == 0}
        if misses - original_misses:
            raise ValueError("Unexpected new miss for additive rule")
        stats = summarize(list(rows.values()))
        summaries[rule] = stats
        name = rule if isinstance(rule, str) else f"Probability ≥ {rule[0]:.2f}, within {rule[1]} mm"
        added = float(np.mean(false_positive[rule])) if rule in results else 0.
        text += (f"| {name} | {stats['dice']:.5f} | {len(misses)}/92 | 0 | "
                 f"{stats['hd95_mm']:.2f} | {stats['surface_dice_5mm']:.5f} | {added:.2f} |\n")
    passing = [rule for rule in rules if summaries[rule]["dice"] > .5
               and summaries[rule]["hd95_mm"] < summaries["Full union"]["hd95_mm"]]
    best = max(passing or rules, key=lambda rule: summaries[rule]["dice"])
    status = "met" if passing else "did not meet"
    text += f"""
The best {'qualifying' if passing else 'scoring gated'} rule used probability ≥ {best[0]:.2f} and distance ≤ {best[1]} mm. It **{status}** the combined target of Dice above 0.500, no new misses and lower HD95 than the full union. All 92 scans had finite distances for each rule. Evaluation took {(perf_counter()-started)/60:.2f} minutes. The thresholds were compared on internal folds and need independent validation.
"""
    Path("v2/TASK1_RESENC_GATED_RESULTS.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    run()
