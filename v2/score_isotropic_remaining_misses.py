"""Audit the three Task 1 misses shared by the 1 mm model and both rescue donors."""
import argparse
from pathlib import Path

from v2.pool_isotropic_crop import load_folds, read


ARCHIVED = {
    "fallback": "Original crop fallback",
    "gated": "Original gated rescue",
    "union": "Original full union",
    "transfer": "Standalone full-volume transfer",
    "transfer_boundary": "Existing boundary rescue",
}
SPACING = {
    "epoch50_crop": "Anisotropic epoch 50",
    "isotropic25": "1 mm epoch 25",
    "control": "Anisotropic continuation",
    "tumor_centered": "Tumor-centered training",
    "control_rescue": "Anisotropic continuation rescue",
    "tumor_centered_rescue": "Tumor-centered rescue",
}


def fold_rows(directory, expected):
    scans = {}
    for path in sorted(directory.glob("fold-*.json")):
        fold = int(path.stem.split("-")[-1])
        rows = read(path)
        keys = {row["case"] for row in rows}
        if (keys != expected[fold] or len(keys) != len(rows) or keys.intersection(scans)
                or any(row["fold"] != fold for row in rows)):
            raise ValueError(f"Unexpected completed case coverage for fold {fold}")
        scans.update((row["case"], row) for row in rows)
    return scans


def report(local, queue):
    frozen = {row["case"]: row for row in load_folds(local, 4)}
    expected = {fold: {case for case, row in frozen.items() if row["fold"] == fold} for fold in range(5)}
    saved = fold_rows(queue / "archived-transfer", expected)
    live = fold_rows(queue / "boundary", expected)
    if saved.keys() != frozen.keys() or live.keys() != frozen.keys():
        raise ValueError("The two verified donor replays must cover the same 92 scans")
    joint = [case for case, row in frozen.items() if row["isotropic50"]["dice"] == 0
             and saved[case]["boundary"]["dice"] == 0 and live[case]["boundary"]["dice"] == 0]
    if len(joint) != 3:
        raise ValueError("Unexpected number of joint misses")
    prior = local / "away-2026-12-26" / "task1-replay-retry"
    replay = {case: metrics for fold in range(5)
              for case, metrics in read(prior / f"fold-{fold}.json")["cases"].items()}
    if replay.keys() != frozen.keys():
        raise ValueError("Archived comparator replay has a different cohort")
    result = [
        "# Task 1 audit of three remaining missed tumors", "",
        "The frozen 1 mm epoch-50 model missed four of 92 tumors. Both fixed donor rules recovered "
        "the same tumor, leaving three misses shared by the 1 mm result and both donor candidates. "
        "This retrospective subset spans folds 3 and 4.", "",
        "| Archived comparator | Joint misses with tumor overlap |",
        "| --- | ---: |",
    ]
    for source, arms in ((replay, ARCHIVED), (frozen, SPACING)):
        for arm, label in arms.items():
            recovered = sum(source[case][arm]["dice"] > 0 for case in joint)
            result.append(f"| {label} | {recovered}/3 |")

    followups = (
        ("inference", "baseline", {"wide": "Wider crop", "full": "Full MRI", "mirror": "Mirroring"}, "added_fp"),
        ("seed43", "original", {"repeat": "Seed 43", "ensemble": "Seed ensemble",
                              "rescued_ensemble": "Seed ensemble + transfer rescue"}, "added_fp"),
    )
    for name, baseline, arms, fp_key in followups:
        rows = fold_rows(queue / name, expected)
        covered = [case for case in joint if case in rows]
        if not covered:
            continue
        if any(rows[case][baseline]["dice"] != 0 for case in covered):
            raise ValueError("Follow-up baseline disagrees with the frozen joint misses")
        result.extend(["", f"### {name.replace('seed43', 'Training seed').capitalize()}",
                       "", f"Coverage includes {len(covered)}/3 joint misses and {len(rows)}/92 scans.",
                       "", "| Arm | Joint misses recovered | Added FP on recovered misses (mL total) | "
                       "Added FP across completed scans (mL/scan) |",
                       "| --- | ---: | ---: | ---: |"])
        for arm, label in arms.items():
            recovered = [case for case in covered if rows[case][arm]["dice"] > 0]
            field = f"{arm}_{fp_key}"
            added_recovered = sum(rows[case][field] for case in recovered)
            added_mean = sum(row[field] for row in rows.values()) / len(rows)
            result.append(f"| {label} | {len(recovered)}/{len(covered)} | {added_recovered:.2f} | {added_mean:.2f} |")
    result.extend(["", "A recovery means any overlap with the reference. Added false-positive volume measures "
                   "new voxels outside the reference relative to the frozen 1 mm prediction."])
    return "\n".join(result) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", required=True, type=Path)
    parser.add_argument("--queue", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.write_text(report(args.local, args.queue), encoding="utf-8")
