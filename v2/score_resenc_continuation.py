"""Compare one longer-trained ResEnc checkpoint with the frozen gated baseline."""
import argparse
import os
from pathlib import Path

import numpy as np

from v2.data_audit import load_split
from v2.metrics import summarize
from v2.pool_task1_crop_folds import read
from v2.predict_task1 import fold_runs
from v2.validate_resenc_external import evaluate_case, file_digest, load_predictor, save


def compare(old, results, minimum_gain):
    if old.keys() != results.keys():
        raise ValueError("Comparison case sets differ")
    original, revised = summarize(list(old.values())), summarize(list(results.values()))
    new_misses = sum(results[case]["dice"] == 0 < old[case]["dice"] for case in old)
    recovered = sum(old[case]["dice"] == 0 < results[case]["dice"] for case in old)
    matched = [case for case in old if all(arm[case]["hd95_mm"] is not None for arm in (old, results))]
    old_hd95, new_hd95 = (float(np.mean([arm[case]["hd95_mm"] for case in matched])) if matched else None
                          for arm in (old, results))
    delta = revised["dice"] - original["dice"]
    return dict(baseline=original, candidate=revised, dice_change=delta, new_misses=new_misses,
                recovered_misses=recovered, matched_hd95_pairs=len(matched), old_matched_hd95=old_hd95,
                new_matched_hd95=new_hd95,
                advance=delta >= minimum_gain and new_misses == 0 and bool(matched) and new_hd95 <= old_hd95)


def run(fold, candidate, out, prior, ensemble):
    os.environ["nnUNet_compile"] = "false"
    import torch

    torch.set_num_threads(2)
    local = Path("v2/local")
    baseline = read(local / "external-validation-replay" / f"fold-{fold}.json")["cases"]
    runs = fold_runs(local, fold)
    report = read(candidate / "best.json")
    epoch = report["epoch"]
    protocol = {100: (50, .001), 150: (100, .0005), 170: (150, .00025)}
    if epoch not in protocol:
        raise ValueError("Expected an epoch-100, epoch-150, or epoch-170 candidate")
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
    if ensemble:
        for stage, stage_epoch in ((runs[2], 50), (ensemble, 100)):
            stage_report = read(stage / "best.json")
            if stage_report["split"] != report["split"]:
                raise ValueError("Ensemble checkpoint belongs to a different split")
            for name in ("plans.json", "dataset.json"):
                current_folder = Path(report["checkpoint"]).parent.parent
                stage_folder = Path(stage_report["checkpoint"]).parent.parent
                if file_digest(current_folder / name) != file_digest(stage_folder / name):
                    raise ValueError(f"Ensemble model {name} differs")
            models[2].list_of_parameters.extend(load_predictor(stage, stage_epoch).list_of_parameters)
    results = {}
    for row in rows:
        case = row["case"]
        result = evaluate_case(row, models, runs, internal=True, verify_saved_masks=False)
        if result["fallback"] != baseline[case]["fallback"]:
            raise ValueError(f"Fixed fallback differed on {case}")
        results[case] = result["gated"]
        print(f"Fold {fold}: {len(results)}/{len(rows)}", flush=True)

    old = {case: arms["gated"] for case, arms in baseline.items()}
    summary = dict(fold=fold, epoch=epoch, **compare(old, results, .02))
    if ensemble:
        summary["ensemble_epochs"] = [50, 100, 150]
    if prior is None and epoch == 150 and not ensemble:
        default_prior = local / f"resenc-long-fold{fold}.json"
        if default_prior.is_file():
            prior = default_prior
    if prior:
        previous = read(prior)
        if previous["fold"] != fold or previous["epoch"] != previous_epoch:
            raise ValueError("Wrong prior trial for the plateau comparison")
        summary["versus_previous"] = compare(previous["cases"], results, .005)
    save(out, dict(**summary, cases=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fold", type=int, choices=range(5))
    parser.add_argument("candidate", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--prior", type=Path, help="Previous stage's local comparison JSON.")
    parser.add_argument("--ensemble-epoch100", type=Path, help="Average the 50, 100 and 150 logits.")
    args = parser.parse_args()
    if args.ensemble_epoch100 and (args.prior or read(args.candidate / "best.json")["epoch"] != 150):
        parser.error("The ensemble requires the epoch-150 candidate and no prior comparison")
    run(args.fold, args.candidate, args.out, args.prior, args.ensemble_epoch100)
