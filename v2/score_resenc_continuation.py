"""Compare one longer-trained ResEnc checkpoint with the frozen gated baseline."""
import argparse
import os
from pathlib import Path

import numpy as np

from v2.data_audit import load_split
from v2.metrics import summarize
from v2.pool_task1_crop_folds import read
from v2.predict_task1 import fold_runs
from v2.validate_resenc_external import evaluate_case, load_predictor, save


def run(fold, candidate, out):
    os.environ["nnUNet_compile"] = "false"
    import torch

    torch.set_num_threads(2)
    local = Path("v2/local")
    baseline = read(local / "external-validation-replay" / f"fold-{fold}.json")["cases"]
    runs = fold_runs(local, fold)
    report = read(candidate / "best.json")
    epoch = report["epoch"]
    protocol = {100: (50, .001), 150: (100, .0005)}
    if epoch not in protocol:
        raise ValueError("Expected an epoch-100 or epoch-150 candidate")
    previous_epoch, restart_lr = protocol[epoch]
    if (report["split"] != read(runs[2] / "best.json")["split"]
            or report["completed_before"] != previous_epoch
            or not report["final_only"] or report["starting_lr"] != restart_lr):
        raise ValueError("Unexpected candidate split or training protocol")
    split = local / "task1-folds" / f"fold-{fold}.json"
    rows = [dict(row, case=Path(row["label"]).stem) for row in load_split(1, "val", manifest=split)]
    if {row["case"] for row in rows} != baseline.keys():
        raise ValueError("Candidate cohort differs from the verified replay")
    models = [load_predictor(runs[0]), load_predictor(runs[1]), load_predictor(candidate, epoch)]
    results = {}
    for row in rows:
        case = row["case"]
        result = evaluate_case(row, models, runs, internal=False)
        if result["fallback"] != baseline[case]["fallback"]:
            raise ValueError(f"Fixed fallback differed on {case}")
        results[case] = result["gated"]
        print(f"Fold {fold}: {len(results)}/{len(rows)}", flush=True)

    old = {case: arms["gated"] for case, arms in baseline.items()}
    original, revised = summarize(list(old.values())), summarize(list(results.values()))
    new_misses = sum(results[case]["dice"] == 0 < old[case]["dice"] for case in old)
    recovered = sum(old[case]["dice"] == 0 < results[case]["dice"] for case in old)
    matched = [case for case in old if all(arm[case]["hd95_mm"] is not None for arm in (old, results))]
    old_hd95, new_hd95 = (float(np.mean([arm[case]["hd95_mm"] for case in matched])) if matched else None
                          for arm in (old, results))
    delta = revised["dice"] - original["dice"]
    save(out, dict(fold=fold, epoch=epoch, baseline=original, candidate=revised, dice_change=delta,
                   new_misses=new_misses, recovered_misses=recovered, matched_hd95_pairs=len(matched),
                   old_matched_hd95=old_hd95, new_matched_hd95=new_hd95,
                   advance=delta >= .02 and new_misses == 0 and bool(matched) and new_hd95 <= old_hd95))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fold", type=int, choices=range(5))
    parser.add_argument("candidate", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.fold, args.candidate, args.out)
