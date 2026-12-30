"""Report paired Task 1 spacing results from completed, frozen folds."""
import argparse
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def checkpoint_cases(folder, epoch):
    prefix = "Experiment directory: "
    log = (folder / f"epoch-{epoch}.log").read_text(encoding="utf-8-sig")
    runs = [Path(line.removeprefix(prefix)) for line in log.splitlines() if line.startswith(prefix)]
    if len(runs) != 1 or read(runs[0] / "completion.json")["epochs"] != epoch:
        raise ValueError(f"Expected one finished epoch-{epoch} run in {folder}")
    report = read(runs[0] / "best.json")
    rows = {row["case"]: row for row in report["cases"]}
    if report["epoch"] != epoch or len(rows) != len(report["cases"]):
        raise ValueError(f"Unexpected checkpoint epoch or duplicate scores in {folder}")
    return report["split"], rows


def load_folds(local, through):
    pooled = {}
    patient_folds = {}
    for fold in range(through + 1):
        folder = local / "task1-isotropic" / f"fold-{fold}"
        if read(folder / "summary.json")["patch_zyx"] != [192, 128, 160]:
            raise ValueError(f"Unexpected fixed patch in fold {fold}")
        manifest = read(local / "task1-folds" / f"fold-{fold}.json")
        labels = [Path(row["label"]).stem for row in manifest["1"]["val"]]
        expected = set(labels)
        split25, early = checkpoint_cases(folder, 25)
        split50, final = checkpoint_cases(folder, 50)
        prior = read(local / "task1-localization" / f"fold-{fold}-results.json")["cases"]
        count = (19, 19, 18, 18, 18)[fold]
        if (manifest["fold"] != fold or len(labels) != count or len(expected) != count
                or split25 != split50 or expected != early.keys() or expected != final.keys()
                or expected != prior.keys() or expected.intersection(pooled)):
            raise ValueError(f"Unexpected or mismatched held-out cohort in fold {fold}")
        for case in sorted(expected):
            group = case.split("_", 1)[0]
            if patient_folds.setdefault(group, fold) != fold:
                raise ValueError("A patient proxy occurs in multiple held-out folds")
            pooled[case] = dict(prior[case], case=case, fold=fold, isotropic25=early[case], isotropic50=final[case])
    return list(pooled.values())


def comparison(rows, before, after):
    baseline = np.array([row[before]["dice"] for row in rows])
    candidate = np.array([row[after]["dice"] for row in rows])
    difference = candidate - baseline
    draws = np.random.default_rng(2026).choice(difference, size=(10000, len(rows)))
    low, high = np.quantile(draws.mean(axis=1), [.025, .975])
    distances = [(row[before]["hd95_mm"], row[after]["hd95_mm"]) for row in rows
                 if all(row[arm]["hd95_mm"] is not None for arm in (before, after))]
    hd95 = "Unavailable"
    if distances:
        old, new = np.mean(distances, axis=0)
        hd95 = f"{old:.2f} / {new:.2f}"
    misses = int(np.count_nonzero(candidate == 0))
    new_misses = int(np.count_nonzero((candidate == 0) & (baseline > 0)))
    recovered = int(np.count_nonzero((baseline == 0) & (candidate > 0)))
    return (f"{baseline.mean():.5f} / {candidate.mean():.5f} | {difference.mean():+.5f} "
            f"[{low:+.5f}, {high:+.5f}] | {misses} | {new_misses} | {recovered} | "
            f"{hd95} | {len(distances)}/{len(rows)}")


def report(rows, folds):
    pairs = [
        ("Anisotropic epoch 50 / isotropic epoch 50", "epoch50_crop", "isotropic50"),
        ("Boundary rescue / isotropic epoch 50", "incumbent", "isotropic50"),
        ("Continued anisotropic crop / isotropic epoch 50", "control", "isotropic50"),
        ("Isotropic epoch 25 / isotropic epoch 50", "isotropic25", "isotropic50"),
    ]
    lines = [
        "# Task 1 isotropic spacing results", "",
        f"Completed {folds}/5 frozen internal folds with {len(rows)} held-out scans. The 1 mm plan "
        "uses a 192 × 128 × 160 mm patch. The earlier plan used about 192 × 114 × 152 mm. "
        "The comparison captures the combined spacing and field-of-view change. Fold 0 was used to "
        "decide whether to expand. Intervals use 10,000 paired scan-bootstrap draws.", "",
        "| Cohort | Comparison | Mean Dice before / after | Dice change [95% interval] | Candidate misses | "
        "New misses | Recovered misses | Matched HD95 before / after (mm) | Finite pairs |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    small = [row for row in rows if row["tumor_ml"] < 5]
    expansion = [row for row in rows if row["fold"] > 0]
    cohorts = (("All scans", rows), ("Expansion folds 1–4", expansion), ("Tumors below 5 mL", small))
    for cohort, subset in cohorts:
        if subset:
            for label, before, after in pairs:
                lines.append(f"| {cohort} | {label} | {comparison(subset, before, after)} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", required=True, type=Path, help="Local workspace containing Task 1 run artifacts")
    parser.add_argument("--through", type=int, choices=range(5), default=4)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = report(load_folds(args.local, args.through), args.through + 1)
    args.out.write_text(result, encoding="utf-8")
