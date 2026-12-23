"""Score a matched ResEnc-L initialization pilot on frozen Task 1 fold zero."""
import argparse
import os
from pathlib import Path

from v2.data_audit import load_split
from v2.pool_task1_crop_folds import read
from v2.predict_task1 import fold_runs
from v2.score_resenc_continuation import compare
from v2.validate_resenc_external import evaluate_case, load_predictor, save


def run(candidate, output):
    os.environ["nnUNet_compile"] = "false"
    import torch

    torch.set_num_threads(2)
    local = Path("v2/local")
    baseline = read(local / "external-validation-replay/fold-0.json")["cases"]
    runs = fold_runs(local, 0)
    report = read(candidate / "best.json")
    expected = read(runs[2] / "best.json")
    if (report["split"] != expected["split"] or report["epoch"] != 25
            or report["completed_before"] != 0 or not report["final_only"]
            or report["plans_identifier"] != "PantherTransfer5GB" or report["starting_lr"] != .001):
        raise ValueError("Unexpected transfer pilot split or training protocol")
    split = local / "task1-folds/fold-0.json"
    rows = [dict(row, case=Path(row["label"]).stem) for row in load_split(1, "val", manifest=split)]
    if {row["case"] for row in rows} != baseline.keys():
        raise ValueError("Pilot cohort differs from the verified replay")
    models = [load_predictor(runs[0]), load_predictor(runs[1]), load_predictor(candidate, 25)]
    scores = {}
    for row in rows:
        case = row["case"]
        result = evaluate_case(row, models, runs, internal=True, verify_saved_masks=False)
        if result["fallback"] != baseline[case]["fallback"]:
            raise ValueError(f"Fixed fallback differed on {case}")
        scores[case] = result["gated"]
        print(f"Paired cases: {len(scores)}/{len(rows)}", flush=True)
    old = {case: arms["gated"] for case, arms in baseline.items()}
    save(output, dict(pretrained=bool(report["pretrained"]), standalone=report["summary"],
                      standalone_misses=report["zero_overlap_cases"], cases=scores,
                      **compare(old, scores, .02)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.candidate, args.output)
