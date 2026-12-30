"""Describe native-grid signals on the persistent Task 1 misses."""
import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy.spatial import cKDTree

from v2.pool_isotropic_crop import load_folds, read
from v2.score_isotropic_remaining_misses import fold_rows
from v2.score_isotropic_union import mask, predictions


def run(local, queue):
    frozen = {row["case"]: row for row in load_folds(local, 4)}
    expected = {fold: {case for case, row in frozen.items() if row["fold"] == fold} for fold in range(5)}
    donor = fold_rows(queue / "archived-transfer", expected)
    boundary = fold_rows(queue / "boundary", expected)
    inference = fold_rows(queue / "inference", expected)
    if any(rows.keys() != frozen.keys() for rows in (donor, boundary, inference)):
        raise ValueError("All verified input arms must cover 92 scans")
    results = []
    for fold in range(5):
        native = read(local / "task1-folds" / f"fold-{fold}.json")
        saved = predictions(local / "task1-isotropic" / f"fold-{fold}", 50)
        for entry in native["1"]["val"]:
            label = Path(entry["label"])
            case = label.stem
            root = Path(native["root"])
            reference = sitk.ReadImage(str(root / label))
            image = sitk.ReadImage(str(root / entry["image"]))
            if not image.IsSameImageGeometryAs(reference):
                raise ValueError("Reference and MRI must be aligned")
            labels = sitk.GetArrayViewFromImage(reference)
            values = sitk.GetArrayViewFromImage(image)
            spacing = np.array(reference.GetSpacing()[::-1])
            tumor, gland = labels == 1, labels == 2
            if not tumor.any() or not gland.any():
                raise ValueError("Expected tumor and pancreas reference labels")
            gland_values = values[gland]
            scale = np.subtract(*np.quantile(gland_values, [.75, .25]))
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError("Expected a nonzero native pancreas signal range")
            signal = (np.median(values[tumor]) - np.median(gland_values)) / scale
            joint = (frozen[case]["isotropic50"]["dice"] == 0 and donor[case]["boundary"]["dice"] == 0
                     and boundary[case]["boundary"]["dice"] == 0)
            distance = None
            if joint:
                prediction = mask(saved / label.name, reference)
                if prediction.any():
                    tree = cKDTree(np.argwhere(prediction) * spacing)
                    distance = float(tree.query(np.argwhere(tumor) * spacing)[0].min())
            results.append(dict(joint=joint, volume=tumor.sum() * spacing.prod() / 1000,
                                contrast=float(signal), coverage=inference[case]["ref_fraction"],
                                distance=distance))
    if len(results) != 92 or sum(row["joint"] for row in results) != 3:
        raise ValueError("Unexpected diagnostic cohort")
    return results


def report(rows):
    groups = {"All held-out scans": rows, "Three joint misses": [row for row in rows if row["joint"]]}
    text = [
        "# Task 1 native-signal diagnostic on persistent misses", "",
        "This retrospective diagnostic uses the frozen native-grid references. It measures tumor volume and "
        "within-scan relative signal using the median tumor minus median pancreas intensity divided by the "
        "pancreas interquartile range. It also checks saved crop coverage and nearest-voxel distance for "
        "nonempty missed predictions. These statistics describe image signal and localization. "
        "They do not establish why a particular tumor was missed.", "",
        "| Cohort | Volume median (min–max), mL | Relative signal median (min–max) | Fully covered by crop |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, cohort in groups.items():
        stats = []
        for key in ("volume", "contrast"):
            values = [row[key] for row in cohort]
            stats.append(f"{np.median(values):.2f} ({min(values):.2f} to {max(values):.2f})")
        coverage = sum(row["coverage"] == 1 for row in cohort)
        text.append(f"| {name} | {' | '.join(stats)} | {coverage}/{len(cohort)} |")
    distances = [row["distance"] for row in groups["Three joint misses"] if row["distance"] is not None]
    text.extend(["", f"{len(distances)} of the three missed predictions were nonempty. The nearest "
                 f"predicted voxel was {min(distances):.1f} to {max(distances):.1f} mm from reference tumor "
                 "voxels on those scans. The other prediction was empty."])
    return "\n".join(text) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, required=True)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(report(run(args.local, args.queue)), encoding="utf-8")
