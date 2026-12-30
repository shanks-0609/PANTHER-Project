"""Score a fixed union of the two archived isotropic masks on held-out scans."""
import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from v2.metrics import tumor_metrics
from v2.pool_isotropic_crop import comparison, load_folds, read


def predictions(folder, epoch):
    prefix = "Experiment directory: "
    lines = (folder / f"epoch-{epoch}.log").read_text(encoding="utf-8-sig").splitlines()
    run, = (Path(line.removeprefix(prefix)) for line in lines if line.startswith(prefix))
    return run / f"best-at-epoch-{epoch}"


def mask(path, reference):
    image = sitk.ReadImage(str(path))
    if not image.IsSameImageGeometryAs(reference):
        raise ValueError("A saved prediction does not align with its native reference")
    return sitk.GetArrayFromImage(image) == 1


def run(local, through):
    rows = {row["case"]: row for row in load_folds(local, through)}
    result = []
    for fold in range(through + 1):
        manifest = read(local / "task1-folds" / f"fold-{fold}.json")
        folder = local / "task1-isotropic" / f"fold-{fold}"
        early = predictions(folder, 25)
        final = predictions(folder, 50)
        for label in sorted(Path(item["label"]) for item in manifest["1"]["val"]):
            row = rows[label.stem]
            reference = sitk.ReadImage(str(Path(manifest["root"]) / label))
            truth = sitk.GetArrayFromImage(reference) == 1
            spacing = reference.GetSpacing()[::-1]
            first = mask(early / label.name, reference)
            second = mask(final / label.name, reference)
            scores = [tumor_metrics(prediction, truth, spacing) for prediction in (first, second)]
            for score, arm in zip(scores, ("isotropic25", "isotropic50")):
                if not np.isclose(score["dice"], row[arm]["dice"], atol=1e-12, rtol=0):
                    raise ValueError("Saved mask Dice differs from its frozen score")
            union = first | second
            added = np.count_nonzero(first & ~second & ~truth) * np.prod(spacing) / 1000
            result.append(dict(row, union=tumor_metrics(union, truth, spacing), added_fp_ml=added))
    return result


def report(rows, folds):
    output = [
        "# Task 1 fixed isotropic checkpoint union", "",
        f"Exploratory comparison on {len(rows)} held-out scans across {folds}/5 internal folds. "
        "The candidate takes the binary union of the archived epoch-25 and epoch-50 masks on "
        "their native MRI grid. The prediction rule uses no reference labels.", "",
        "| Cohort | Dice before / union | Dice change [95% interval] | Union misses | "
        "New misses | Recovered | Matched HD95 before / union (mm) | Finite pairs | Added FP (mL/scan) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    expansion = [row for row in rows if row["fold"] > 0]
    for name, cohort in (("All scans", rows), ("Expansion folds 1–4", expansion)):
        if cohort:
            fp = np.mean([row["added_fp_ml"] for row in cohort])
            output.append(f"| {name} | {comparison(cohort, 'isotropic50', 'union')} | {fp:.2f} |")
    return "\n".join(output) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", required=True, type=Path)
    parser.add_argument("--through", type=int, choices=range(5), default=4)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.write_text(report(run(args.local, args.through), args.through + 1), encoding="utf-8")
