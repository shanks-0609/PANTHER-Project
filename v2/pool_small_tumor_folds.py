"""Compare the small-tumor continuation against the frozen additive rule."""
import csv
import json
import shutil
from pathlib import Path
from statistics import mean, median

from v2.metrics import summarize
from v2.pool_task1_crop_folds import digest, load_pairs, read
from v2.score_additive_tumor_rescue import experiment

LOCAL = Path("v2/local")
BACKUPS = Path("../Panther-backup-20261222-190947")


def archive_folds(logs):
    runtime = 0.
    for fold in range(5):
        path = experiment(logs, fold)
        best = read(path / "best.json")
        config = read(path / "config.json")
        complete = read(path / "completion.json")
        rows = [json.loads(line) for line in (path / "epochs.jsonl").read_text().splitlines()]
        if (best["epoch"] != 56 or complete["epochs"] != 56 or config["completed_before"] != 50
                or not config["final_only"] or [row["epoch"] for row in rows] != list(range(51, 57))
                or sum("summary" in row for row in rows) != 1):
            raise ValueError(f"Targeted fold {fold} did not follow the fixed protocol")
        checkpoint = Path(best["checkpoint"])
        archive = BACKUPS / f"nnunet-small-tumor-fold{fold}-epoch56"
        archive.mkdir(exist_ok=True)
        for source in (checkpoint, checkpoint.parent.parent / "plans.json",
                       checkpoint.parent.parent / "dataset.json", path / "best.json",
                       path / "config.json", path / "epochs.jsonl"):
            destination = archive / source.name
            if not destination.exists():
                shutil.copy2(source, destination)
            if digest(destination) != digest(source):
                raise ValueError(f"Targeted fold {fold} backup mismatch")
        runtime += complete["elapsed_seconds"]
    return runtime


def compare():
    original = read(LOCAL / "targeted-reference-scores.json")
    targeted = read(LOCAL / "targeted-small-tumor-scores.json")
    full, crop, _, _ = load_pairs(LOCAL, BACKUPS)
    standard = original["fixed_rescue"]
    continued = targeted["fixed_rescue"]
    empty = targeted["empty_fallback"]
    if not (standard.keys() == continued.keys() == empty.keys() == full.keys()) or len(standard) != 92:
        raise ValueError("Paired case coverage differs")
    if abs(summarize(list(standard.values()))["dice"] - 0.50069) > 0.000005:
        raise ValueError("The original additive comparison was not reproduced")
    runtime = archive_folds(LOCAL / "nnunet-small-tumor")
    with (LOCAL / "small-tumor-gpu.csv").open(encoding="utf-8-sig", newline="") as file:
        temperatures = list(csv.DictReader(file))
    peak = max(float(row["temperature_c"]) for row in temperatures)
    vram = max(int(row["vram_mib"]) for row in temperatures)

    def missed(rows):
        return {key for key, row in rows.items() if row["dice"] == 0}

    old_miss = missed(standard)
    old_empty_miss = missed(original["empty_fallback"])
    joint_miss = missed(full) & missed(crop)
    methods = (standard, empty, continued)
    stats = [summarize(list(method.values())) for method in methods]
    matched = [key for key in standard if all(method[key]["hd95_mm"] is not None for method in methods)]

    def table_line(name, values):
        return "| " + " | ".join((name, *values)) + " |"

    table = [
        table_line("Mean tumor Dice", [f"{s['dice']:.5f}" for s in stats]),
        table_line("Median tumor Dice", [f"{median(r['dice'] for r in m.values()):.5f}" for m in methods]),
        table_line("Zero-overlap scans", [f"{len(missed(m))}/92" for m in methods]),
        table_line("New misses versus original additive rule", [str(len(missed(m) - old_miss)) for m in methods]),
        table_line("New misses versus original empty-only fallback", [str(len(missed(m) - old_empty_miss)) for m in methods]),
        table_line("Original joint misses recovered", [str(len(joint_miss - missed(m))) for m in methods]),
        table_line("Empty masks", [str(s["empty_predictions"]) for s in stats]),
        table_line("Mean 5 mm Surface Dice", [f"{s['surface_dice_5mm']:.5f}" for s in stats]),
        table_line("Mean HD95 (mm)", [f"{s['hd95_mm']:.2f}" for s in stats]),
        table_line("Scans with finite distances", [f"{s['finite_distance_cases']}/92" for s in stats]),
        table_line(f"Mean HD95 on the same {len(matched)} finite scans (mm)",
                   [f"{mean(m[key]['hd95_mm'] for key in matched):.2f}" for m in methods]),
        table_line("Volume RMSE (mL)", [f"{s['volume_rmse_ml']:.2f}" for s in stats]),
    ]
    pass_rule = [
        stats[i]["dice"] > 0.5
        and not (missed(methods[i]) - old_miss)
        and mean(methods[i][key]["hd95_mm"] for key in matched)
        < mean(standard[key]["hd95_mm"] for key in matched)
        for i in (1, 2)
    ]
    result = ("At least one fixed continuation met the Dice, miss and matched HD95 criteria."
              if any(pass_rule) else
              "Neither fixed continuation met all three Dice, miss and matched HD95 criteria.")
    text = f"""# Small-tumor training continuation

Each crop-trained fold resumed from its frozen epoch-50 model, optimizer and scaler. Cases with native reference tumor volumes at or below the training fold median received twice the usual case-sampling weight. Those volumes came only from that fold's training labels. The original data augmentation and foreground-patch rule were retained. Each model ran six extra epochs with a polynomial learning rate starting at 0.001. The final epoch was evaluated once on the original held-out scans. All 92 case pairs, native output grids, split fingerprints and original checkpoint backups were verified.

| Metric | Original additive rule | Continuation with empty fallback | Continuation with same additive rule |
| --- | ---: | ---: | ---: |
{chr(10).join(table)}

The additive rule in both columns is fixed at the previous 0.90 confidence gate and 0.25 soft-focus probability cutoff. {result} The five joint misses were assessed after training, with their labels excluded from the corresponding fold's training and sampling decisions.

The five continuations took {runtime/60:.2f} minutes in total, including final fold scoring after initialization. Peak sampled GPU temperature was {peak:.2f}°C and peak sampled device memory was {vram} MiB. All five continuation checkpoints and their plans were copied and checked by SHA-256. The original checkpoints were preserved.

This is a paired internal comparison. Repeating another six epochs at the same restart rate without case weighting would be necessary to isolate the effect of the sampling change. The evaluation does not establish independent performance.
"""
    Path("v2/TASK1_SMALL_TUMOR_RESULTS.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    compare()
