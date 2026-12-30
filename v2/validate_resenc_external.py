"""Replay frozen PANTHER inference or score a source-confirmed external cohort."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import distance_transform_edt, find_objects

from v2.data_audit import load_split
from v2.metrics import summarize
from v2.nnunet_crop_fold import pancreas_roi
from v2.pool_task1_crop_folds import read
from v2.score_additive_tumor_rescue import experiment, score
from v2.score_resenc_reuse import tumor

ARMS = ("fallback", "union", "gated")


def load_predictor(run, epoch=50):
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    report = read(run / "best.json")
    if report["epoch"] != epoch:
        raise ValueError(f"Expected an epoch-{epoch} checkpoint in {run}")
    checkpoint = Path(report["checkpoint"])
    predictor = nnUNetPredictor(use_mirroring=False, perform_everything_on_device=False,
                               allow_tqdm=False, device=torch.device("cuda"))
    predictor.initialize_from_trained_model_folder(str(checkpoint.parent.parent), ("all",),
                                                   checkpoint_name=checkpoint.name)
    return predictor


def infer(predictor, image, probabilities=False):
    # nnU-Net's SimpleITK reader uses z, y, x arrays and spacing of the same order.
    reader = predictor.plans_manager.image_reader_writer_class()
    from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
    if type(reader) is not SimpleITKIO:
        raise ValueError(f"Unexpected nnU-Net reader {reader}")
    spacing = np.asarray(image.GetSpacing()[::-1], dtype=float)
    data = sitk.GetArrayFromImage(image)[None].astype(np.float32, copy=False)
    properties = {"spacing": spacing.tolist()}
    result = predictor.predict_single_npy_array(data, properties,
                                                save_or_return_probabilities=probabilities)
    labels = result[0] if probabilities else result
    if labels.shape != data.shape[1:] or not np.isin(np.unique(labels), (0, 1, 2)).all():
        raise ValueError("Unexpected prediction shape or class IDs")
    return result


def predict(models, image):
    standard, crop, resenc = models
    full = infer(standard, image)
    full_grid = sitk.GetImageFromArray(full)
    full_grid.CopyInformation(image)
    roi = pancreas_roi(full_grid)
    if roi is None:
        cropped = infer(crop, image) == 1
    else:
        size, offset = roi
        cropped = np.zeros(full.shape, dtype=bool)
        box = tuple(slice(a, a + n) for a, n in zip(offset[::-1], size[::-1], strict=True))
        cropped[box] = infer(crop, sitk.RegionOfInterest(image, size, offset)) == 1

    base = cropped if cropped.any() else full == 1
    labels, probabilities = infer(resenc, image, probabilities=True)
    extra = labels == 1
    gland = full == 2
    gated = base.copy()
    if extra.any() and gland.any():
        spacing = np.asarray(image.GetSpacing()[::-1])
        extent = find_objects(gland, max_label=1)[0]
        padding = np.ceil(20 / spacing).astype(int)
        window = tuple(slice(max(0, edge.start - pad), min(n, edge.stop + pad))
                       for edge, pad, n in zip(extent, padding, gland.shape, strict=True))
        distance = distance_transform_edt(~gland[window], sampling=spacing)
        gated[window] |= extra[window] & (probabilities[1][window] >= .80) & (distance <= 20)
    return (full, cropped, extra), dict(fallback=base, union=base | extra, gated=gated)


def rescue(transfer, gate):
    if gate.any() and not np.any(transfer & gate):
        return transfer | gate, True
    return transfer, False


def extend_boundary(transfer, gate, spacing):
    """Add gate voxels within 3 mm for overlapping masks, on the original grid."""
    if not np.any(transfer & gate):
        return transfer
    extent = find_objects(transfer, max_label=1)[0]
    padding = np.ceil(3 / spacing).astype(int)
    window = tuple(slice(max(0, edge.start - pad), min(n, edge.stop + pad))
                   for edge, pad, n in zip(extent, padding, transfer.shape, strict=True))
    candidate = gate[window] & ~transfer[window]
    if not candidate.any():
        return transfer
    distance = distance_transform_edt(~transfer[window], sampling=spacing)
    result = transfer.copy()
    result[window] |= candidate & (distance <= 3)
    return result


def boundary_mask(transfer, gate, spacing):
    disjoint, triggered = rescue(transfer, gate)
    return disjoint if triggered else extend_boundary(transfer, gate, np.asarray(spacing))


def transfer_masks(predictor, image, gate):
    transfer = infer(predictor, image) == 1
    return transfer, boundary_mask(transfer, gate, image.GetSpacing()[::-1])


def external_cases(manifest):
    rows = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if (len(rows) != 119 or len({row["case"] for row in rows}) != 119
            or len({row["patient"] for row in rows}) != 119
            or any(row["source"] != "ICM Montpellier" for row in rows)):
        raise ValueError("Expected 119 source-confirmed ICM positives with unique case and patient IDs")
    for row in rows:
        for key in ("image", "label"):
            row[key] = str((manifest.parent / row[key]).resolve(strict=True))
    for key in ("image", "label"):
        digests = {row["case"]: file_digest(Path(row[key])) for row in rows}
        if len(set(digests.values())) != 119:
            raise ValueError(f"Duplicate external {key} files")
        for row in rows:
            row[f"{key}_sha256"] = digests[row["case"]]
    return rows


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def evaluate_case(row, models, runs, internal, verify_saved_masks=True):
    image = sitk.ReadImage(row["image"])
    parts, masks = predict(models[:3], image)
    ref = sitk.ReadImage(row["label"])
    truth = sitk.GetArrayViewFromImage(ref)
    allowed = (0, 1, 2) if internal else (0, 1)
    if not image.IsSameImageGeometryAs(ref) or not np.isin(np.unique(truth), allowed).all() or not (truth == 1).any():
        raise ValueError(f"Invalid positive reference for {row['case']}")
    if internal and verify_saved_masks:
        full, cropped, extra = parts
        for mask, run in zip((cropped, extra), runs[1:3], strict=True):
            if not np.array_equal(mask, tumor(run, row["case"], ref)):
                raise ValueError(f"Prediction changed on {row['case']} in {run}")
        standard = sitk.ReadImage(str(runs[0] / "best-at-epoch-50" / f"{row['case']}.mha"))
        if not standard.IsSameImageGeometryAs(ref) or not np.array_equal(full, sitk.GetArrayViewFromImage(standard)):
            raise ValueError(f"Full-volume prediction changed on {row['case']}")
    if len(models) == 4:
        transfer, masks["transfer_boundary"] = transfer_masks(models[3], image, masks["gated"])
        masks["transfer"] = transfer
        if internal:
            if verify_saved_masks and not np.array_equal(transfer, tumor(runs[3], row["case"], ref)):
                raise ValueError(f"Transfer prediction changed on {row['case']}")
            # The archived scorer used label spacing. An aligned image can still
            # differ by one floating-point step at the inclusive 3 mm cutoff.
            masks["archived_transfer_boundary"] = boundary_mask(transfer, masks["gated"], ref.GetSpacing()[::-1])
    return {name: score(mask, truth == 1, ref.GetSpacing()[::-1]) for name, mask in masks.items()}


def aggregate(results, external, arms=ARMS):
    flat = [case for fold in results for case in fold.values()]
    matched = [case for case in flat if all(case[arm]["hd95_mm"] is not None for arm in arms)]
    summaries = {}
    for name in arms:
        summaries[name] = summarize([case[name] for case in flat])
        summaries[name]["zero_overlap"] = sum(case[name]["dice"] == 0 for case in flat)
        summaries[name]["new_misses"] = sum(case[name]["dice"] == 0 < case["fallback"]["dice"] for case in flat)
        if "transfer_boundary" in arms:
            summaries[name]["new_misses_vs_gate"] = sum(
                case[name]["dice"] == 0 < case["gated"]["dice"] for case in flat)
        summaries[name]["matched_hd95_mm"] = float(np.mean([case[name]["hd95_mm"] for case in matched])) if matched else None
    report = {"summary": summaries, "matched_hd95_pairs": len(matched),
              "fold_summaries": [{name: summarize([case[name] for case in fold.values()]) for name in arms}
                                 for fold in results]}
    if external and len(results) == 5:
        ids = sorted(results[0])
        dice = {arm: np.mean([[fold[case][arm]["dice"] for case in ids] for fold in results], axis=0)
                for arm in arms}
        differences = {"gated_minus_fallback": dice["gated"] - dice["fallback"]}
        if "transfer_boundary" in arms:
            differences["transfer_boundary_minus_gated"] = dice["transfer_boundary"] - dice["gated"]
        samples = np.random.default_rng(2026).integers(0, len(ids), (10000, len(ids)))
        report["patient_bootstrap95"] = {
            key: np.quantile(values[samples].mean(axis=1), [.025, .975]).tolist()
            for key, values in {**dice, **differences}.items()}
        gated = summaries["gated"]
        report["delta_from_internal_dice"] = gated["dice"] - .51504
        reference_matched = [
            case for case in flat if all(case[arm]["hd95_mm"] is not None for arm in ARMS)
        ]
        report["replication_target_met"] = (gated["dice"] > .50 and gated["new_misses"] == 0
                                           and bool(reference_matched)
                                           and bool(np.mean([case["gated"]["hd95_mm"] for case in reference_matched]) <
                                                    np.mean([case["union"]["hd95_mm"] for case in reference_matched])))
    return report


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def run(out, manifest, include_transfer=False):
    os.environ["nnUNet_compile"] = "false"
    import torch

    torch.set_num_threads(2)
    local = Path("v2/local")
    arms = ARMS
    if include_transfer:
        from v2.pool_resenc_transfer import transfer_run

        arms += ("transfer", "transfer_boundary")
    external = external_cases(manifest) if manifest else None
    out.mkdir(parents=True, exist_ok=True)
    results = []
    started = perf_counter()
    for fold in range(5):
        split = local / "task1-folds" / f"fold-{fold}.json"
        rows = external or [dict(row, case=Path(row["label"]).stem) for row in load_split(1, "val", manifest=split)]
        runs = [experiment(local / f"nnunet-{prefix}fold{fold}", fold) for prefix in ("", "crop", "resenc-")]
        if include_transfer:
            runs.append(transfer_run(local, fold))
        weights = [Path(read(run / "best.json")["checkpoint"]) for run in runs]
        fingerprint = {"manifest": file_digest(manifest or split),
                       "models": [{p.name: file_digest(p) for p in
                                   (weight, weight.parent.parent / "plans.json",
                                    weight.parent.parent / "dataset.json")} for weight in weights],
                       "runner": file_digest(Path(__file__)),
                       "external_data": hashlib.sha256(json.dumps(external, sort_keys=True).encode()).hexdigest()}
        progress = out / f"fold-{fold}.json"
        state = read(progress) if progress.exists() else {"fingerprint": fingerprint, "cases": {}}
        if state["fingerprint"] != fingerprint or not set(state["cases"]) <= {row["case"] for row in rows}:
            raise ValueError(f"Inputs changed for saved fold {fold}")
        pending = [row for row in rows if row["case"] not in state["cases"]]
        if pending:
            models = [load_predictor(run) for run in runs]
            if include_transfer:
                from v2.nnunet_pilot import cool_if_needed
            for row in pending:
                if include_transfer:
                    cool_if_needed()
                state["cases"][row["case"]] = evaluate_case(row, models, runs, internal=external is None)
                save(progress, state)
                print(f"Fold {fold}: {len(state['cases'])}/{len(rows)}", flush=True)
            del models
            torch.cuda.empty_cache()
        if include_transfer and external is None:
            recorded = read(local / "transfer-ct" / "boundary" / f"fold-{fold}.json")
            if recorded.keys() != state["cases"].keys() or any(
                    row["archived_transfer_boundary"] != recorded[case]["boundary_score"]
                    for case, row in state["cases"].items()):
                raise ValueError(f"Transfer boundary scores changed on internal fold {fold}")
        results.append(state["cases"])
        summary_arms = arms + ("archived_transfer_boundary",) if include_transfer and external is None else arms
        save(out / "summary.json", aggregate(results, external is not None, summary_arms))
    if external is None:
        summary = aggregate(results, False, summary_arms)["summary"]
        expected = {"fallback": (.48851, 8, 25.55), "union": (.49749, 4, 54.26),
                    "gated": (.51504, 4, 34.40)}
        if include_transfer:
            expected["archived_transfer_boundary"] = (.57824, 3, 24.51)
            expected["transfer"] = (.56180, 5, 25.13)
        for arm, (dice, misses, hd95) in expected.items():
            row = summary[arm]
            if (row["cases"], round(row["dice"], 5), row["zero_overlap"], round(row["hd95_mm"], 2)) != (92, dice, misses, hd95):
                raise ValueError(f"Internal replay did not match published {arm} results")
    print(f"Finished in {(perf_counter() - started) / 60:.2f} minutes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="Source-confirmed ICM manifest. Omit for internal replay.")
    parser.add_argument("--include-transfer", action="store_true", help="Also evaluate frozen transfer and 3 mm rescue.")
    args = parser.parse_args()
    run(args.out, args.manifest, args.include_transfer)
