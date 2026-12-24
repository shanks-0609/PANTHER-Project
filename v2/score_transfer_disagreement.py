"""Audit and score a fixed disjoint-mask rescue for epoch-50 transfer."""
import argparse
import os
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy.spatial import cKDTree

from v2.data_audit import load_split
from v2.nnunet_pilot import cool_if_needed
from v2.pool_resenc_transfer import load_fold, transfer_run
from v2.predict_task1 import fold_runs
from v2.score_additive_tumor_rescue import score
from v2.score_resenc_continuation import compare
from v2.score_resenc_reuse import tumor
from v2.validate_resenc_external import load_predictor, predict, save


def rescue(transfer, gate):
    if gate.any() and not np.any(transfer & gate):
        return transfer | gate, True
    return transfer, False


def case_result(row, models, candidate, gate_scores, transfer_scores):
    image = sitk.ReadImage(row["image"])
    reference = sitk.ReadImage(row["label"])
    case = Path(row["label"]).stem
    if not image.IsSameImageGeometryAs(reference):
        raise ValueError(f"Input geometry mismatch on {case}")
    spacing = np.asarray(reference.GetSpacing()[::-1])
    truth = sitk.GetArrayViewFromImage(reference) == 1
    pretrained = tumor(candidate, case, reference)
    _, masks = predict(models, image)
    gate = masks["gated"]
    prediction, triggered = rescue(pretrained, gate)
    for mask, prior in ((pretrained, transfer_scores[case]), (gate, gate_scores[case])):
        replay = score(mask, truth, spacing)
        if replay["dice"] != prior["dice"] or replay["empty_prediction"] != prior["empty_prediction"]:
            raise ValueError(f"Baseline replay mismatch on {case}")
    audit = None
    if transfer_scores[case]["dice"] == 0 < gate_scores[case]["dice"]:
        nearest = None
        if pretrained.any():
            nearest = float(cKDTree(np.argwhere(truth) * spacing).query(np.argwhere(pretrained) * spacing)[0].min())
        audit = dict(empty=not pretrained.any(), nearest_truth_mm=nearest,
                     predictions_overlap=bool(np.any(pretrained & gate)))
    return dict(score=score(prediction, truth, spacing), triggered=triggered, audit=audit,
                added_false_positive_ml=float(np.count_nonzero(prediction & ~pretrained & ~truth)
                                              * spacing.prod() / 1000))


def run(out):
    os.environ["nnUNet_compile"] = "false"
    import torch

    torch.set_num_threads(2)
    local = Path("v2/local")
    out.mkdir(parents=True, exist_ok=True)
    all_transfer, all_gate, all_cases = {}, {}, {}
    for fold in range(5):
        gate, transfer = load_fold(local, fold)
        if all_gate.keys() & gate.keys():
            raise ValueError("Duplicate held-out case across folds")
        rows = load_split(1, "val", manifest=local / "task1-folds" / f"fold-{fold}.json")
        models = [load_predictor(run) for run in fold_runs(local, fold)]
        candidate = transfer_run(local, fold)
        cases = {}
        for row in rows:
            cool_if_needed()
            case = Path(row["label"]).stem
            cases[case] = case_result(row, models, candidate, gate, transfer)
            print(f"Fold {fold}: {len(cases)}/{len(rows)}", flush=True)
        if cases.keys() != gate.keys():
            raise ValueError("Incomplete fold coverage")
        save(out / f"fold-{fold}.json", cases)
        all_transfer.update(transfer)
        all_gate.update(gate)
        all_cases.update(cases)
        del models
        torch.cuda.empty_cache()
    if len(all_cases) != 92:
        raise ValueError("Expected 92 distinct cases")

    hybrid = {case: row["score"] for case, row in all_cases.items()}
    arms = {"Frozen gate": all_gate, "Standalone transfer": all_transfer, "Disjoint-mask rescue": hybrid}
    common = [case for case in hybrid if all(arm[case]["hd95_mm"] is not None for arm in arms.values())]
    text = ["# Transfer disagreement rescue", "",
            "Before scoring, freeze the rule to preserve the epoch-50 pretrained mask and add the frozen gate only when it predicts tumor and the masks do not overlap. The rule uses no reference labels during inference.", "",
            "| Method | Mean tumor Dice | Zero-overlap scans | Mean HD95 (mm), common scans | Finite HD95 cases |",
            "| --- | ---: | ---: | ---: | ---: |"]
    for name, rows in arms.items():
        dice = np.mean([row["dice"] for row in rows.values()])
        misses = sum(row["dice"] == 0 for row in rows.values())
        hd95 = np.mean([rows[case]["hd95_mm"] for case in common])
        finite = sum(row["hd95_mm"] is not None for row in rows.values())
        text.append(f"| {name} | {dice:.5f} | {misses}/92 | {hd95:.2f} | {finite}/92 |")
    paired = compare(all_transfer, hybrid, .0)
    audit = [row for row in all_cases.values() if row["audit"] is not None]
    recovered = sum(row["score"]["dice"] > 0 for row in audit)
    triggered = sum(row["triggered"] for row in all_cases.values())
    false_positive = np.mean([row["added_false_positive_ml"] for row in all_cases.values()])
    text += ["", f"The rule triggered on {triggered}/92 scans, changed Dice by {paired['dice_change']:+.5f}, "
             f"and recovered {paired['recovered_misses']} misses with {paired['new_misses']} new misses versus standalone transfer. "
             f"Added false-positive volume averaged {false_positive:.2f} mL per scan. Matched HD95 uses {len(common)}/92 common scans.", "",
             f"On the {len(audit)} new misses introduced by standalone transfer versus the frozen gate, "
             f"{sum(row['audit']['empty'] for row in audit)} transfer masks were empty, "
             f"{sum(row['audit']['predictions_overlap'] for row in audit)} overlapped the frozen gate, and the rule recovered {recovered}. "
             "The comparison remains internal. No model was retrained.", ""]
    (out / "results.md").write_text("\n".join(text), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
