"""Score a matched ResEnc-L initialization pilot on frozen Task 1 fold zero."""
import argparse
import os
from pathlib import Path

import SimpleITK as sitk

from v2.data_audit import load_split
from v2.nnunet_pilot import cool_if_needed
from v2.pool_task1_crop_folds import read
from v2.predict_task1 import fold_runs
from v2.score_resenc_continuation import compare
from v2.score_additive_tumor_rescue import score
from v2.validate_resenc_external import evaluate_case, load_predictor, predict, save


def run(candidate, output, additive=False):
    os.environ["nnUNet_compile"] = "false"
    import torch

    torch.set_num_threads(2)
    local = Path("v2/local")
    baseline = read(local / "external-validation-replay/fold-0.json")["cases"]
    runs = fold_runs(local, 0)
    report = read(candidate / "best.json")
    expected = read(runs[2] / "best.json")
    epoch = report["epoch"]
    protocols = {25: (0, .001), 50: (25, .0005), 70: (50, .00025)}
    if (report["split"] != expected["split"] or epoch not in protocols or not report["final_only"]
            or report["plans_identifier"] != "PantherTransfer5GB"
            or (report["completed_before"], report["starting_lr"]) != protocols[epoch]):
        raise ValueError("Unexpected transfer pilot split or training protocol")
    initial = report
    while initial["epoch"] != 25:
        predecessor = read(Path(initial["resumed_from"]))
        if (predecessor["epoch"] != protocols[initial["epoch"]][0]
                or predecessor["split"] != report["split"]
                or predecessor["plans_identifier"] != report["plans_identifier"]):
            raise ValueError("Transfer continuation came from a different pilot")
        initial = predecessor
    split = local / "task1-folds/fold-0.json"
    rows = [dict(row, case=Path(row["label"]).stem) for row in load_split(1, "val", manifest=split)]
    if {row["case"] for row in rows} != baseline.keys():
        raise ValueError("Pilot cohort differs from the verified replay")
    models = [load_predictor(runs[0]), load_predictor(runs[1]), load_predictor(candidate, epoch)]
    frozen = [*models[:2], load_predictor(runs[2])] if additive else None
    scores = {}
    for row in rows:
        cool_if_needed()
        case = row["case"]
        if frozen:
            image = sitk.ReadImage(row["image"])
            reference = sitk.ReadImage(row["label"])
            if not image.IsSameImageGeometryAs(reference):
                raise ValueError(f"Bad reference geometry on {case}")
            truth = sitk.GetArrayViewFromImage(reference) == 1
            spacing = reference.GetSpacing()[::-1]
            _, existing = predict(frozen, image)
            if score(existing["gated"], truth, spacing) != baseline[case]["gated"]:
                raise ValueError(f"Frozen gate differed on {case}")
            _, replacement = predict(models, image)
            scores[case] = score(existing["gated"] | replacement["gated"], truth, spacing)
        else:
            result = evaluate_case(row, models, runs, internal=True, verify_saved_masks=False)
            if result["fallback"] != baseline[case]["fallback"]:
                raise ValueError(f"Fixed fallback differed on {case}")
            scores[case] = result["gated"]
        print(f"Paired cases: {len(scores)}/{len(rows)}", flush=True)
    old = {case: arms["gated"] for case, arms in baseline.items()}
    save(output, dict(epoch=epoch, pretrained=bool(initial["pretrained"]), additive=additive, standalone=report["summary"],
                      standalone_misses=report["zero_overlap_cases"], cases=scores,
                      **compare(old, scores, .02)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--additive", action="store_true", help="Preserve the frozen gate and add the new gated mask")
    args = parser.parse_args()
    run(args.candidate, args.output, args.additive)
