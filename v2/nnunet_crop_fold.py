"""Prepare a single-fold pancreas-crop experiment with native-grid evaluation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import find_objects, label

from v2.data_audit import load_split
from v2.nnunet_dataset import prepare


def pancreas_roi(segmentation):
    data = sitk.GetArrayViewFromImage(segmentation)
    components, count = label(data == 2)
    if not count:
        return None
    counts = np.bincount(components.ravel())
    counts[0] = 0
    bounds = find_objects(components, max_label=count)[counts.argmax() - 1]
    margins = np.ceil(20. / np.asarray(segmentation.GetSpacing()[::-1])).astype(int)
    starts = [max(0, bound.start - pad) for bound, pad in zip(bounds, margins, strict=True)]
    stops = [min(n, bound.stop + pad) for bound, pad, n in zip(bounds, margins, data.shape, strict=True)]
    return ([int(hi - lo) for lo, hi in zip(starts[::-1], stops[::-1], strict=True)],
            [int(lo) for lo in starts[::-1]])


def crop_fold(workspace, fold, standard_run):
    original = json.loads(fold.read_text(encoding="utf-8"))
    best = json.loads((standard_run / "best.json").read_text(encoding="utf-8"))
    if best["epoch"] != 50 or best["split"]["split_sha256"] != hashlib.sha256(fold.read_bytes()).hexdigest():
        raise ValueError("Expected fixed epoch-50 predictions from this fold")
    training = load_split(1, "train", manifest=fold)
    held = load_split(1, "val", manifest=fold)
    if {Path(row["label"]).stem for row in held} != {row["case"] for row in best["cases"]}:
        raise ValueError("Held-out cases differ from the comparator")
    workspace.mkdir(parents=True, exist_ok=False)
    offsets = {}
    cropped_rows = {}
    training_coverage = []
    for name, rows in (("train", training), ("val", held)):
        directory = workspace / "cropped" / name
        directory.mkdir(parents=True)
        cropped_rows[name] = []
        for row in rows:
            image_path, label_path = Path(row["image"]), Path(row["label"])
            image = sitk.ReadImage(str(image_path))
            crop_source = label_path if name == "train" else (
                standard_run / "best-at-epoch-50" / label_path.name)
            pancreas = sitk.ReadImage(str(crop_source))
            if not image.IsSameImageGeometryAs(pancreas):
                raise ValueError(f"Wrong pancreas grid for {image_path.name}")
            roi = pancreas_roi(pancreas)
            if roi is None:
                cropped_rows[name].append(row)
                continue
            size, offset = roi
            new_image = directory / image_path.name
            sitk.WriteImage(sitk.RegionOfInterest(image, size, offset), str(new_image), True)
            new_label = label_path
            if name == "train":
                crop_label = sitk.RegionOfInterest(pancreas, size, offset)
                training_coverage.append(float(np.count_nonzero(sitk.GetArrayViewFromImage(crop_label) == 1)
                                               / np.count_nonzero(sitk.GetArrayViewFromImage(pancreas) == 1)))
                new_label = directory / label_path.name
                sitk.WriteImage(crop_label, str(new_label), True)
            else:
                offsets[label_path.stem] = offset
            cropped_rows[name].append(dict(image=str(new_image), label=str(new_label)))
    if not training_coverage or not any(training_coverage):
        raise ValueError("Training crops contain no tumor")
    manifest = workspace / "crop_split.json"
    payload = {**original, "1": cropped_rows, "crop_offsets": offsets,
               "source_fold_sha256": hashlib.sha256(fold.read_bytes()).hexdigest()}
    manifest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Predicted pancreas crops on {len(offsets)} of {len(held)} held-out scans. "
          f"Training crops median tumor coverage: {np.median(training_coverage):.3f}.", flush=True)
    prepare(workspace, manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("fold", type=Path)
    parser.add_argument("standard_run", type=Path)
    args = parser.parse_args()
    crop_fold(args.workspace.resolve(), args.fold.resolve(), args.standard_run.resolve())
