"""Paired exploratory test of pancreas-guided crop inference without retraining."""
import argparse
import hashlib
import os
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import find_objects, label

from v2.data_audit import MANIFEST, load_split
from v2.metrics import summarize, tumor_metrics
from v2.nnunet_pilot import read_json, write_json


def run(report):
    os.environ["nnUNet_compile"] = "false"
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    baseline = read_json(report)
    if baseline["split"]["split_sha256"] != hashlib.sha256(MANIFEST.read_bytes()).hexdigest():
        raise ValueError("The development split changed")
    cases = load_split(1, "val")
    initial = {row["case"]: row for row in baseline["cases"]}
    assert len(cases) == len(initial) == 19
    assert {Path(row["label"]).stem for row in cases} == initial.keys()
    torch.set_num_threads(2)
    checkpoint = Path(baseline["checkpoint"])
    predictor = nnUNetPredictor(use_mirroring=False, perform_everything_on_device=False,
                               allow_tqdm=False, device=torch.device("cuda"))
    predictor.initialize_from_trained_model_folder(str(checkpoint.parent.parent), ("all",),
                                                   checkpoint_name=checkpoint.name)
    output = Path(mkdtemp(prefix="anatomy-crop-", dir=report.parent.parent))
    print(f"Anatomy crop directory: {output}", flush=True)
    (output / "crops").mkdir()
    (output / "predictions").mkdir()
    (output / "native").mkdir()
    rows = []
    started = perf_counter()
    fallback = 0
    for index, case in enumerate(cases, 1):
        case_id = Path(case["label"]).stem
        image = sitk.ReadImage(case["image"])
        reference = sitk.ReadImage(case["label"])
        original = sitk.ReadImage(str(report.parent / f"best-at-epoch-{baseline['epoch']:02d}" / f"{case_id}.mha"))
        if not image.IsSameImageGeometryAs(original) or not reference.IsSameImageGeometryAs(original):
            raise ValueError("Incorrect native grid")
        original_array = sitk.GetArrayViewFromImage(original)
        components, count = label(original_array == 2)
        prediction = original
        if count:
            counts = np.bincount(components.ravel())
            counts[0] = 0
            bounds = find_objects(components, max_label=count)[counts.argmax() - 1]
            margin = np.ceil(20. / np.asarray(image.GetSpacing()[::-1])).astype(int)
            region = tuple(slice(max(0, b.start - m), min(n, b.stop + m))
                           for b, m, n in zip(bounds, margin, original_array.shape))
            offset = [int(segment.start) for segment in region[::-1]]
            size = [int(segment.stop - segment.start) for segment in region[::-1]]
            cropped = sitk.RegionOfInterest(image, size, offset)
            source = output / "crops" / f"{case_id}_0000.mha"
            stem = output / "predictions" / case_id
            sitk.WriteImage(cropped, str(source), True)
            predictor.predict_from_files_sequential([[str(source)]], [str(stem)])
            crop_mask = sitk.ReadImage(str(stem.with_suffix(".mha")))
            if not cropped.IsSameImageGeometryAs(crop_mask):
                raise ValueError("Incorrect crop prediction grid")
            crop_tumor = sitk.GetArrayFromImage(crop_mask) == 1
            if crop_tumor.any():
                result = (original_array == 2).astype(np.uint8) * 2
                result[region][crop_tumor] = 1
                prediction = sitk.GetImageFromArray(result)
                prediction.CopyInformation(original)
        if prediction is original:
            fallback += 1
        sitk.WriteImage(prediction, str(output / "native" / f"{case_id}.mha"), True)
        rows.append(dict(case=case_id, **tumor_metrics(
            sitk.GetArrayViewFromImage(prediction), sitk.GetArrayViewFromImage(reference),
            reference.GetSpacing()[::-1])))
        print(f"Completed scan {index}/{len(cases)}", flush=True)
    missed = {row["case"] for row in rows if row["dice"] == 0}
    prior_missed = {case for case, row in initial.items() if row["dice"] == 0}
    stats = summarize(rows)
    record = dict(epoch=baseline["epoch"], summary=stats, zero_overlap_cases=len(missed),
                  recovered=len(prior_missed - missed), new_misses=len(missed - prior_missed),
                  fallback_cases=fallback, seconds=perf_counter() - started,
                  peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20), cases=rows)
    write_json(output / "comparison.json", record)
    print({key: value for key, value in record.items() if key != "cases"}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    run(parser.parse_args().report.resolve())
