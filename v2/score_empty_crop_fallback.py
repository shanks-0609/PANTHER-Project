"""Score the empty-crop fallback from paired out-of-fold masks."""
import argparse
from pathlib import Path
from statistics import mean, median

from v2.metrics import summarize
from v2.pool_task1_crop_folds import load_pairs


def compare(local, backups, out):
    full, crop, _, _ = load_pairs(local, backups)
    switched = {case for case, row in crop.items() if row["empty_prediction"]}
    fallback = {case: full[case] if case in switched else row for case, row in crop.items()}

    def missed(rows):
        return {case for case, row in rows.items() if row["dice"] == 0}

    crop_misses, fallback_misses = missed(crop), missed(fallback)
    common = [case for case in full if all(rows[case]["hd95_mm"] is not None
                                         for rows in (full, crop, fallback))]
    methods = (full, crop, fallback)
    summaries = [summarize(list(rows.values())) for rows in methods]
    n = len(full)

    def line(label, values):
        return "| " + " | ".join([label, *values]) + " |"

    rows = [
        line("Mean tumor Dice", [f"{s['dice']:.5f}" for s in summaries]),
        line("Median tumor Dice", [f"{median(r['dice'] for r in m.values()):.5f}" for m in methods]),
        line("Zero-overlap scans", [f"{len(missed(m))}/{n}" for m in methods]),
        line("Empty tumor masks", [f"{s['empty_predictions']}/{n}" for s in summaries]),
        line("Mean 5 mm Surface Dice", [f"{s['surface_dice_5mm']:.5f}" for s in summaries]),
        line("Mean HD95 (mm)", [f"{s['hd95_mm']:.2f}" for s in summaries]),
        line("Finite boundary distances", [f"{s['finite_distance_cases']}/{n}" for s in summaries]),
        line(f"Mean HD95 on the same {len(common)} finite scans (mm)",
             [f"{mean(m[case]['hd95_mm'] for case in common):.2f}" for m in methods]),
        line("Tumor volume RMSE (mL)", [f"{s['volume_rmse_ml']:.2f}" for s in summaries]),
    ]
    gain = summaries[2]["dice"] - summaries[1]["dice"]
    recovered = len(crop_misses - fallback_misses)
    lost = len(fallback_misses - crop_misses)
    target = "reached" if summaries[2]["dice"] >= 0.5 else "fell short of"
    text = f"""# Task 1 empty-crop fallback

The rule uses the full-volume tumor mask if the crop-trained model predicts zero tumor voxels. In all other cases it uses the crop-trained result. It was evaluated on the same {n} audited out-of-fold scans as the [paired comparison](TASK1_CROP_POOLED_RESULTS.md). Saved masks from both models were scored in original scan coordinates. The rule selects exactly one already scored mask per scan, so its metrics can be recomputed directly from the selected per-scan records. Split fingerprints, native grids, exact paired case coverage and checkpoint backups passed verification.

| Metric | Full-volume | Crop-trained | Empty-crop fallback |
| --- | ---: | ---: | ---: |
{chr(10).join(rows)}

The rule switched **{len(switched)} of {n} scans**, recovered **{recovered}** crop misses and introduced **{lost}** new misses relative to crop alone. Mean Dice improved by **{100 * gain:.2f} percentage points** and {target} 0.50000. The rule leaves nonempty masks in place, including masks with no tumor overlap.

The crop pipeline already requires the full-volume prediction to locate the pancreas. The fallback selects between those existing masks and requires no additional model pass. This is a retrospective comparison on the same internal folds. Independent performance remains unmeasured.
"""
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("v2/TASK1_EMPTY_CROP_FALLBACK.md"))
    args = parser.parse_args()
    compare(Path("v2/local"), Path("../Panther-backup-20261222-190947"), args.out)
