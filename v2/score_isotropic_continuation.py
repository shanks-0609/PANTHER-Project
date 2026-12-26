"""Verify and report finished epoch-95 isotropic continuation folds."""
import argparse
from pathlib import Path

from v2.pool_isotropic_crop import checkpoint_cases, comparison, read


def experiment(log):
    prefix = "Experiment directory: "
    run, = (Path(line.removeprefix(prefix))
            for line in log.read_text(encoding="utf-8-sig").splitlines()
            if line.startswith(prefix))
    return run


def collect(local, tail=False):
    spacing = local / "task1-isotropic"
    result = {}
    baseline_epoch, target, restart_lr = (95, 120, .000125) if tail else (50, 95, .00025)
    log_directory = "continuation-tail" if tail else "continuation"
    for fold in range(2 if tail else 5):
        log = spacing / log_directory / f"fold-{fold}.log"
        if not log.exists():
            continue
        try:
            new_run = experiment(log)
        except ValueError:
            continue
        if not (new_run / "completion.json").exists():
            continue
        original_folder = spacing / f"fold-{fold}"
        old_run = experiment(original_folder / "epoch-50.log")
        split, old_cases = checkpoint_cases(original_folder, 50)
        if tail:
            old_run = experiment(spacing / "continuation" / f"fold-{fold}.log")
            baseline = read(old_run / "best.json")
            verified = collect(local)
            old_cases = {case: row["candidate"] for case, row in verified[fold].items()}
            if baseline["split"] != split:
                raise ValueError("The late continuation baseline is from another split")
        best = read(new_run / "best.json")
        complete = read(new_run / "completion.json")
        prior = read(local / "task1-localization" / f"fold-{fold}-results.json")["cases"]
        new_cases = {row["case"]: row for row in best["cases"]}
        flags = (best["epoch"] == complete["epochs"] == target, best["completed_before"] == baseline_epoch,
                 best["plans_identifier"] == "PantherCropTransfer1mm",
                 best["patch_size_zyx"] == [192, 128, 160], best["final_only"],
                 best["starting_lr"] == restart_lr, Path(best["resumed_from"]) == old_run / "best.json",
                 best["split"] == split, len(new_cases) == len(best["cases"]),
                 new_cases.keys() == old_cases.keys() == prior.keys())
        if not all(flags):
            raise ValueError(f"Fold {fold} differs from the frozen continuation protocol")
        result[fold] = {case: dict(prior[case], baseline=old_cases[case], candidate=new_cases[case])
                        for case in sorted(new_cases)}
    if not result:
        raise ValueError("No verified continuation folds")
    all_cases = [case for rows in result.values() for case in rows]
    if len(set(all_cases)) != len(all_cases) or (len(result) == 5 and len(all_cases) != 92):
        raise ValueError("Unexpected continuation cohort")
    return result


def report(folds, tail=False):
    baseline, target, total, restart_lr = (95, 120, 2, "0.000125") if tail else (50, 95, 5, "0.00025")
    text = [
        "# Task 1 isotropic continuation",
        "",
        f"The 1 mm CT-pretrained crop model resumes from epoch {baseline} with its optimizer and scaler. "
        f"The restart learning rate is {restart_lr}. Each fold uses {target - baseline} additional epochs "
        f"and is evaluated on its original held-out scans at epoch {target}. Results describe the internal cohort.",
        "",
        f"| Cohort | Comparator | Mean Dice before / epoch {target} | Dice change [95% interval] | "
        f"Epoch-{target} misses | New misses | Recovered misses | Matched HD95 before / epoch {target} (mm) | Finite pairs |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    merged = [row for rows in folds.values() for row in rows.values()]
    for fold, rows in folds.items():
        outcome = comparison(list(rows.values()), "baseline", "candidate")
        text.append(f"| Fold {fold} | Isotropic epoch {baseline} | {outcome} |")
    cohorts = [(f"{len(folds)}/{total} completed folds", merged),
               ("Tumors below 5 mL", [row for row in merged if row["tumor_ml"] < 5])]
    for name, rows in cohorts:
        if rows:
            for label, arm in ((f"Isotropic epoch {baseline}", "baseline"), ("Boundary rescue", "incumbent")):
                text.append(f"| {name} | {label} | {comparison(rows, arm, 'candidate')} |")
    return "\n".join(text) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tail", action="store_true", help="Report the optional epoch-120 continuation")
    args = parser.parse_args()
    args.out.write_text(report(collect(args.local, args.tail), args.tail), encoding="utf-8")
