"""Compare native-grid predictions from one checkpoint with and without mirroring."""
import argparse
import hashlib
import os
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

from v2.data_audit import MANIFEST, load_split
from v2.metrics import summarize
from v2.nnunet_pilot import read_json, score_holdout, write_json


def compare(report):
    os.environ["nnUNet_compile"] = "false"
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    best = read_json(report)
    if best["split"]["split_sha256"] != hashlib.sha256(MANIFEST.read_bytes()).hexdigest():
        raise ValueError("Checkpoint and validation split differ")
    cases = load_split(1, "val")
    assert len(cases) == len(best["cases"]) == 19
    assert {Path(row["label"]).stem for row in cases} == {row["case"] for row in best["cases"]}
    checkpoint = Path(best["checkpoint"])
    workspace = report.parent.parent
    result_dir = Path(mkdtemp(prefix="mirroring-", dir=workspace))
    print(f"Mirroring directory: {result_dir}", flush=True)
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    predictor = nnUNetPredictor(use_mirroring=True, perform_everything_on_device=False,
                               allow_tqdm=False, device=torch.device("cuda"))
    predictor.initialize_from_trained_model_folder(str(checkpoint.parent.parent), ("all",),
                                                   checkpoint_name=checkpoint.name)
    if not predictor.allowed_mirroring_axes:
        raise RuntimeError("No trained mirroring axes available")
    started = perf_counter()
    rows = score_holdout(predictor, cases, result_dir)
    elapsed = perf_counter() - started
    score = summarize(rows)
    zero = sum(row["dice"] == 0 for row in rows)
    baseline = best["summary"]
    initial_zero = best["zero_overlap_cases"]
    selected = score["dice"] > baseline["dice"] and zero <= initial_zero
    old_cases = {row["case"]: row for row in best["cases"]}
    recovered = sum(row["dice"] > 0 and old_cases[row["case"]]["dice"] == 0 for row in rows)
    new_misses = sum(row["dice"] == 0 and old_cases[row["case"]]["dice"] > 0 for row in rows)
    record = dict(epoch=best["epoch"], summary=score, zero_overlap_cases=zero, cases=rows,
                  recovered=recovered, new_misses=new_misses, seconds=elapsed,
                  peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20),
                  mirroring_axes=predictor.allowed_mirroring_axes, preferred=selected)
    write_json(result_dir / "comparison.json", record)
    delta = 100 * (score["dice"] - baseline["dice"])
    direction = "higher" if delta >= 0 else "lower"

    def metric(summary, key, digits=2):
        value = summary[key]
        return f"{value:.{digits}f}" if value is not None else "Undefined"

    text = f"""# nnU-Net inference with mirroring

The continuation finished at epoch 67 after 15 epochs without a new best. Its epoch-52 checkpoint reached **{baseline['dice']:.5f}** tumor Dice. This paired inference experiment reused that checkpoint and the same 19 validation scans with no additional training. The only model inference change was enabling nnU-Net's built-in mirroring on the trained axes {tuple(predictor.allowed_mirroring_axes)}.

| Metric | Standard inference | Mirroring |
| --- | ---: | ---: |
| Mean tumor Dice | {baseline['dice']:.5f} | {score['dice']:.5f} |
| Zero-overlap scans | {initial_zero}/19 | {zero}/19 |
| Empty masks | {baseline['empty_predictions']} | {score['empty_predictions']} |
| Mean 5 mm surface Dice | {baseline['surface_dice_5mm']:.5f} | {score['surface_dice_5mm']:.5f} |
| Mean HD95 (mm) | {metric(baseline, 'hd95_mm')} | {metric(score, 'hd95_mm')} |
| Cases with finite boundary distances | {baseline['finite_distance_cases']} | {score['finite_distance_cases']} |
| Time for validation, export and scoring (s) | {best['validation_seconds']:.2f} | {elapsed:.2f} |

Mirroring scored {abs(delta):.2f} percentage points {direction}, recovered overlap on {recovered} prior misses and introduced {new_misses} new misses. Peak PyTorch reserved memory was {record['peak_reserved_mib']} MiB. The two original misses both had nonempty masks located away from the reference tumor.

{'Carry mirroring forward as a validation candidate.' if selected else 'Keep standard inference for the current checkpoint.'} The selection rule requires higher mean Dice and no increase in zero-overlap cases. This comparison uses the same development split that selected the checkpoint. Performance on independent scans remains unmeasured.
"""
    (result_dir / "NNUNET_MIRRORING_RESULTS.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    compare(parser.parse_args().report.resolve())
