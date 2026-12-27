"""Test the frozen boundary-rescue model as a donor for 1 mm Task 1 predictions."""
import argparse
import os
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from v2.nnunet_pilot import cool_if_needed, write_json
from v2.pool_isotropic_crop import comparison, load_folds, read
from v2.pool_resenc_transfer import transfer_run
from v2.predict_task1 import fold_runs
from v2.score_additive_tumor_rescue import score
from v2.score_isotropic_union import mask, predictions
from v2.validate_resenc_external import boundary_mask, load_predictor, predict, transfer_masks


ARMS = {
    "empty": "Empty-mask fallback",
    "boundary": "Disjoint rescue + 3 mm extension",
    "union": "Full mask union",
}


def evaluate(native, donor, truth, spacing, frozen, expected_donor):
    original = score(native, truth, spacing)
    if not np.isclose(original["dice"], frozen["isotropic50"]["dice"], atol=1e-12, rtol=0):
        raise ValueError("Saved 1 mm prediction differs from its frozen Dice")
    donor_score = score(donor, truth, spacing)
    if donor_score != expected_donor:
        raise ValueError("Boundary-rescue replay differs from its frozen scores")
    candidates = {
        "empty": native if native.any() else donor,
        "boundary": boundary_mask(native, donor, spacing),
        "union": native | donor,
    }
    scale = float(np.prod(spacing)) / 1000
    result = dict(frozen, isotropic50=original, donor=donor_score)
    for name, candidate in candidates.items():
        added = candidate & ~native
        result[name] = score(candidate, truth, spacing)
        result[f"{name}_changed"] = bool(added.any())
        result[f"{name}_fp_ml"] = float(np.count_nonzero(added & ~truth) * scale)
        result[f"{name}_tp_ml"] = float(np.count_nonzero(added & truth) * scale)
    return result


def replay(local, out):
    os.environ["nnUNet_compile"] = "false"
    import torch

    torch.set_num_threads(2)
    rows = {row["case"]: row for row in load_folds(local, 4)}
    result = []
    out.mkdir(parents=True, exist_ok=False)
    for fold in range(5):
        manifest = read(local / "task1-folds" / f"fold-{fold}.json")
        archived = predictions(local / "task1-isotropic" / f"fold-{fold}", 50)
        models = [load_predictor(run) for run in fold_runs(local, fold)]
        transfer = load_predictor(transfer_run(local, fold))
        cohort = []
        for entry in manifest["1"]["val"]:
            cool_if_needed()
            data = Path(manifest["root"])
            label = Path(entry["label"])
            reference = sitk.ReadImage(str(data / label))
            image = sitk.ReadImage(str(data / entry["image"]))
            if not image.IsSameImageGeometryAs(reference):
                raise ValueError("MRI and reference geometry differ")
            truth = sitk.GetArrayFromImage(reference) == 1
            if not truth.any():
                raise ValueError("Expected a positive reference")
            case = rows[label.stem]
            if case["fold"] != fold:
                raise ValueError("Unexpected held-out fold")
            native = mask(archived / label.name, reference)
            _, masks = predict(models, image)
            _, donor = transfer_masks(transfer, image, masks["gated"])
            cohort.append(evaluate(native, donor, truth, reference.GetSpacing()[::-1], case, case["incumbent"]))
            print(f"Fold {fold}: verified {len(cohort)}/{len(manifest['1']['val'])}", flush=True)
        write_json(out / f"fold-{fold}.json", cohort)
        result.extend(cohort)
        del models, transfer
        torch.cuda.empty_cache()
    if {row["case"] for row in result} != rows.keys() or len(result) != len(rows):
        raise ValueError("Unexpected replay coverage")
    (out / "results.md").write_text(report(result), encoding="utf-8")


def replay_archived_transfer(local, out):
    rows = {row["case"]: row for row in load_folds(local, 4)}
    out.mkdir(parents=True, exist_ok=False)
    result = []
    for fold in range(5):
        manifest = read(local / "task1-folds" / f"fold-{fold}.json")
        archived = predictions(local / "task1-isotropic" / f"fold-{fold}", 50)
        transfer = transfer_run(local, fold) / "best-at-epoch-50"
        replay = local / "away-2026-12-26" / "task1-replay-retry" / f"fold-{fold}.json"
        expected = read(replay)["cases"]
        cohort = []
        for entry in manifest["1"]["val"]:
            label = Path(entry["label"])
            reference = sitk.ReadImage(str(Path(manifest["root"]) / label))
            truth = sitk.GetArrayFromImage(reference) == 1
            case = rows[label.stem]
            if not truth.any() or case["fold"] != fold:
                raise ValueError("Unexpected reference for the frozen fold")
            native = mask(archived / label.name, reference)
            donor = mask(transfer / label.name, reference)
            cohort.append(evaluate(native, donor, truth, reference.GetSpacing()[::-1], case,
                                   expected[label.stem]["transfer"]))
        write_json(out / f"fold-{fold}.json", cohort)
        result.extend(cohort)
    if {row["case"] for row in result} != rows.keys() or len(result) != len(rows):
        raise ValueError("Unexpected transfer mask coverage")
    name = "archived standalone CT-pretrained full-volume transfer"
    (out / "results.md").write_text(report(result, name), encoding="utf-8")


def report(rows, donor_name="existing boundary-rescue"):
    misses = [row for row in rows if row["isotropic50"]["dice"] == 0]
    covered = sum(row["donor"]["dice"] > 0 for row in misses)
    empty = sum(row["isotropic50"]["empty_prediction"] for row in misses)
    output = [
        "# Task 1 boundary-rescue audit of the 1 mm model", "",
        f"Across {len(rows)} frozen internal scans, the 1 mm epoch-50 model missed {len(misses)} tumors. "
        f"{empty} of those masks were empty. The {donor_name} prediction overlapped "
        f"{covered} of the missed tumors. The two predictions jointly missed {len(misses) - covered}.", "",
        f"The donor is the {donor_name} output on the same held-out fold. The primary rule adds "
        "the donor mask when disjoint and adds donor voxels within 3 mm of the 1 mm prediction when overlapping. "
        "Empty-mask fallback and full union are fixed comparators. All rules use predictions alone. "
        "False-positive volume counts newly added voxels outside the reference tumor.", "",
        "| Rule | Mean Dice before / after | Dice change [95% interval] | Misses | New misses | Recovered | "
        "Matched HD95 before / after (mm) | Finite pairs | Changed scans | Added FP (mL/scan) | "
        "Added FP p95 / max (mL) | Added TP / FP on recovered scans (mL) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, label in ARMS.items():
        fp = np.array([row[f"{arm}_fp_ml"] for row in rows])
        changed = sum(row[f"{arm}_changed"] for row in rows)
        recovered = [row for row in misses if row[arm]["dice"] > 0]
        recover_volume = " / ".join(f"{sum(row[f'{arm}_{key}_ml'] for row in recovered):.2f}" for key in ("tp", "fp"))
        output.append(f"| {label} | {comparison(rows, 'isotropic50', arm)} | {changed}/{len(rows)} | "
                      f"{fp.mean():.2f} | {np.quantile(fp, .95):.2f} / {fp.max():.2f} | {recover_volume} |")
    output.extend(["", "These data were used for internal model development. The four missed tumors "
                        "are a retrospective audit subset."])
    return "\n".join(output) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--archived-transfer", action="store_true", help="Use the archived standalone donor masks")
    args = parser.parse_args()
    scorer = replay_archived_transfer if args.archived_transfer else replay
    scorer(args.local, args.out)
