"""Compare fixed inference changes on the frozen 1 mm Task 1 checkpoint."""
import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from v2.nnunet_pilot import cool_if_needed, write_json
from v2.pool_isotropic_crop import comparison, load_folds, read
from v2.score_additive_tumor_rescue import score
from v2.score_isotropic_union import mask, predictions
from v2.validate_resenc_external import infer, load_predictor


ARMS = {"wide": "Crop extended by 20 mm", "full": "Full MRI", "mirror": "Original crop with mirroring"}


def crop_mask(model, volume, low, high):
    size = [int(value) for value in high - low]
    crop = sitk.RegionOfInterest(volume, size, [int(value) for value in low])
    prediction = np.zeros(volume.GetSize()[::-1], dtype=bool)
    region = tuple(slice(int(a), int(b)) for a, b in zip(low[::-1], high[::-1], strict=True))
    prediction[region] = infer(model, crop) == 1
    return prediction, region


def held_out_crops(local, fold, native_path):
    path = local / f"nnunet-cropfold{fold}" / "crop_split.json"
    manifest = read(path)
    if manifest["source_fold_sha256"] != hashlib.sha256(native_path.read_bytes()).hexdigest():
        raise ValueError("Crop source differs from the frozen native fold")
    return manifest, {Path(row["label"]).stem: row for row in manifest["1"]["val"]}


def run(local, out):
    os.environ["nnUNet_compile"] = "false"
    import torch

    torch.set_num_threads(2)
    out.mkdir(parents=True, exist_ok=False)
    frozen = {row["case"]: row for row in load_folds(local, 4)}
    all_scores = []
    for fold in range(5):
        manifest_path = local / "task1-folds" / f"fold-{fold}.json"
        native = read(manifest_path)
        crop, crops = held_out_crops(local, fold, manifest_path)
        archived = predictions(local / "task1-isotropic" / f"fold-{fold}", 50)
        model = load_predictor(archived.parent)
        if not model.allowed_mirroring_axes:
            raise ValueError("The frozen checkpoint has no trained mirroring axes")
        rows = []
        for row in native["1"]["val"]:
            cool_if_needed()
            label = Path(row["label"])
            case = label.stem
            image = sitk.ReadImage(str(Path(native["root"]) / row["image"]))
            reference = sitk.ReadImage(str(Path(native["root"]) / label))
            if not image.IsSameImageGeometryAs(reference) or frozen[case]["fold"] != fold:
                raise ValueError("Native scan differs from its frozen fold or reference")
            truth = sitk.GetArrayFromImage(reference) == 1
            spacing = reference.GetSpacing()[::-1]
            archived_mask = mask(archived / label.name, reference)
            reader = sitk.ImageFileReader()
            reader.SetFileName(str(Path(crop["root"]) / crops[case]["image"]))
            reader.ReadImageInformation()
            low = np.array(crop["crop_offsets"][case])
            high = low + reader.GetSize()
            model.use_mirroring = False
            original, region = crop_mask(model, image, low, high)
            if not np.array_equal(original, archived_mask):
                raise ValueError("Standard crop replay differs from the frozen mask")
            baseline = score(original, truth, spacing)
            if not np.isclose(baseline["dice"], frozen[case]["isotropic50"]["dice"], atol=1e-12, rtol=0):
                raise ValueError("Standard crop Dice differs from the frozen score")
            padding = np.ceil(20 / np.asarray(image.GetSpacing())).astype(int)
            wide, wide_region = crop_mask(model, image, np.maximum(0, low - padding),
                                          np.minimum(image.GetSize(), high + padding))
            full = infer(model, image) == 1
            model.use_mirroring = True
            mirrored, _ = crop_mask(model, image, low, high)
            results = dict(baseline=baseline, fold=fold, case=case,
                           ref_fraction=float(truth[region].sum() / truth.sum()),
                           wide_ref_fraction=float(truth[wide_region].sum() / truth.sum()))
            for name, prediction in zip(ARMS, (wide, full, mirrored), strict=True):
                results[name] = score(prediction, truth, spacing)
                results[f"{name}_added_fp"] = float(np.count_nonzero(prediction & ~original & ~truth) *
                                                     np.prod(spacing) / 1000)
            rows.append(results)
            print(f"Fold {fold}: verified {len(rows)}/{len(crops)}", flush=True)
        write_json(out / f"fold-{fold}.json", rows)
        all_scores.extend(rows)
        del model
        torch.cuda.empty_cache()
    if len(all_scores) != len(frozen) or {row["case"] for row in all_scores} != frozen.keys():
        raise ValueError("Unexpected held-out coverage")
    (out / "results.md").write_text(report(all_scores), encoding="utf-8")


def report(rows):
    misses = [row for row in rows if row["baseline"]["dice"] == 0]
    excluded = sum(row["ref_fraction"] == 0 for row in misses)
    retained = sum(row["ref_fraction"] == 1 for row in misses)
    widened = [row["wide_ref_fraction"] for row in misses if row["ref_fraction"] == 0]
    output = [
        "# Task 1 crop coverage and inference checks", "",
        f"Replayed the frozen 1 mm epoch-50 checkpoint on {len(rows)} internal scans. Among "
        f"{len(misses)} original misses, {excluded} reference tumors were fully outside the original crop "
        f"and {retained} were fully inside. The wider crop retained "
        f"{', '.join(f'{fraction:.1%}' for fraction in widened) or 'no excluded tumors'} of the tumor "
        "volume for each fully excluded miss.", "",
        "The wider crop adds 20 mm of padding in each direction to the saved crop. "
        "The full-MRI arm runs the same crop-trained checkpoint over the native scan. "
        "The mirroring arm uses the checkpoint's trained axes and the original crop. "
        "These comparisons are exploratory. Added false positives are newly predicted voxels "
        "outside the reference tumor and exclude voxels already predicted by the baseline.", "",
        "| Arm | Mean Dice before / after | Dice change [95% interval] | Misses | New misses | Recovered | "
        "Matched HD95 before / after (mm) | Finite pairs | Added FP (mL/scan) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, label in ARMS.items():
        fp = np.mean([row[f"{arm}_added_fp"] for row in rows])
        output.append(f"| {label} | {comparison(rows, 'baseline', arm)} | {fp:.2f} |")
    return "\n".join(output) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.local, args.out)
