"""Compare standalone epoch-50 transfer and the frozen gate on matched out-of-fold scans."""
import argparse
from pathlib import Path

from v2.data_audit import load_split
from v2.pool_task1_crop_folds import read
from v2.predict_task1 import fold_runs
from v2.score_resenc_continuation import compare


def transfer_run(local, fold):
    root = local / "transfer-ct"
    log = root / (f"fold-{fold}-50.log" if fold else "transfer50-train.log")
    prefix = "Experiment directory: "
    return Path(next(line.removeprefix(prefix) for line in log.read_text().splitlines()
                     if line.startswith(prefix)))


def load_fold(local, fold):
    root = local / "transfer-ct"
    run = transfer_run(local, fold)
    report = read(run / "best.json")
    initial = read(Path(report["resumed_from"]))
    reference = read(fold_runs(local, fold)[2] / "best.json")
    completion = read(run / "completion.json")
    if (report["epoch"] != 50 or completion["epochs"] != 50 or report["completed_before"] != 25
            or initial["epoch"] != 25 or initial["completed_before"] != 0
            or report["starting_lr"] != .0005 or initial["starting_lr"] != .001
            or not report["final_only"] or not initial["final_only"]
            or report["plans_identifier"] != "PantherTransfer5GB"
            or initial["plans_identifier"] != report["plans_identifier"]
            or initial["split"] != report["split"] or report["split"] != reference["split"]
            or Path(initial["pretrained"]).resolve() != (root / "checkpoint_final.pth").resolve()):
        raise ValueError(f"Unexpected transfer protocol in fold {fold}")
    if report["patch_size_zyx"] != [64, 96, 128] or report["batch_size"] != 1:
        raise ValueError(f"Unexpected patch or batch size in fold {fold}")
    held = load_split(1, "val", manifest=local / "task1-folds" / f"fold-{fold}.json")
    baseline = read(local / "external-validation-replay" / f"fold-{fold}.json")["cases"]
    transfer = {row["case"]: row for row in report["cases"]}
    if (len(transfer) != len(report["cases"]) or transfer.keys() != baseline.keys()
            or transfer.keys() != {Path(row["label"]).stem for row in held}):
        raise ValueError(f"Unexpected evaluation cases in fold {fold}")
    return {case: arms["gated"] for case, arms in baseline.items()}, transfer


def table_row(label, baseline, transfer):
    paired = compare(baseline, transfer, .02)
    old, new = paired["baseline"], paired["candidate"]
    old_misses = sum(row["dice"] == 0 for row in baseline.values())
    new_misses = sum(row["dice"] == 0 for row in transfer.values())
    def mm(value):
        return f"{value:.2f}" if value is not None else "—"
    return (f"| {label} | {len(transfer)} | {old['dice']:.5f} | {new['dice']:.5f} | "
            f"{old_misses} | {new_misses} | {paired['new_misses']} | {paired['recovered_misses']} | "
            f"{mm(paired['old_matched_hd95'])} | {mm(paired['new_matched_hd95'])} | "
            f"{paired['matched_hd95_pairs']} |")


def run(through, out):
    local = Path("v2/local")
    text = ["# Epoch-50 pretrained ResEnc-L comparison", "",
            "Standalone transfer uses the published pre-MRI initialization and a frozen fold-specific training set. "
            "Each run starts at LR 0.001 for 25 epochs, then resumes through epoch 50 at LR 0.0005. "
            "Metrics use the held-out MRI grid. Fold 0 informed the recipe. Folds 1–4 test whether the result carries over within the existing dataset.", "",
            "| Cohort | Scans | Frozen gate Dice | Transfer Dice | Frozen gate misses | Transfer misses | New misses | Recovered misses | Frozen gate HD95 (mm) | Transfer HD95 (mm) | Matched HD95 scans |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    old_all, new_all = {}, {}
    for fold in range(through + 1):
        old, new = load_fold(local, fold)
        if old_all.keys() & old.keys():
            raise ValueError("A scan appeared in multiple held-out folds")
        old_all.update(old)
        new_all.update(new)
        text.append(table_row(f"Fold {fold}", old, new))
        if fold == 0:
            pilot_cases = set(old)
    if through == 4:
        if len(old_all) != 92 or len(old_all) - len(pilot_cases) != 73:
            raise ValueError("Unexpected pooled cohort sizes")
        text.append(table_row("Folds 1–4", {k: v for k, v in old_all.items() if k not in pilot_cases},
                              {k: v for k, v in new_all.items() if k not in pilot_cases}))
        text.append(table_row("All five folds", old_all, new_all))
    text.extend(["", "A miss is a tumor with zero overlap. HD95 compares only scans with a finite distance under both approaches. This is internal evaluation.", ""])
    temporary = out.with_suffix(".tmp")
    temporary.write_text("\n".join(text), encoding="utf-8")
    temporary.replace(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", type=int, choices=range(5), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.through, args.out)
