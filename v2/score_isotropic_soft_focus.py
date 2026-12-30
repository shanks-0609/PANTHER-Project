"""Test one fixed anatomy-constrained soft proposal on the seed ensemble."""
import argparse
import os
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import distance_transform_edt

from v2.nnunet_pilot import cool_if_needed, write_json
from v2.pool_isotropic_crop import comparison, load_folds, read
from v2.pool_resenc_transfer import transfer_run
from v2.run_isotropic_seed_repeat import verified_training_run
from v2.score_additive_tumor_rescue import largest_soft_focus, score
from v2.score_isotropic_continuation import experiment
from v2.score_isotropic_inference_checks import held_out_crops
from v2.score_isotropic_remaining_misses import fold_rows
from v2.score_isotropic_union import mask, predictions
from v2.validate_resenc_external import boundary_mask, infer, load_predictor


def completed_run(folder, epoch, options):
    runs = []
    for log in sorted(folder.glob(f"epoch-{epoch}-attempt-*.log")):
        try:
            run = experiment(log)
        except ValueError:
            continue
        if (run / "completion.json").is_file():
            runs.append(verified_training_run(run, epoch, options))
    if len(runs) != 1:
        raise ValueError(f"Expected one completed seed experiment at epoch {epoch}")
    return runs[0]


def soft_proposal(probabilities, labels, base, spacing):
    pancreas = labels == 2
    if not pancreas.any():
        return np.zeros(base.shape, dtype=bool)
    near = distance_transform_edt(~pancreas, sampling=spacing) <= 10
    voxel_ml = float(np.prod(spacing)) / 1000
    return largest_soft_focus(probabilities[1], near & ~base, .25, voxel_ml)


def run(local, queue, out):
    os.environ["nnUNet_compile"] = "false"
    import torch

    torch.set_num_threads(2)
    frozen = {row["case"]: row for row in load_folds(local, 4)}
    expected = {fold: {case for case, row in frozen.items() if row["fold"] == fold} for fold in range(5)}
    seed = fold_rows(queue / "seed43", expected)
    transfer = fold_rows(queue / "archived-transfer", expected)
    boundary = fold_rows(queue / "boundary", expected)
    if seed.keys() != frozen.keys() or transfer.keys() != frozen.keys() or boundary.keys() != frozen.keys():
        raise ValueError("All three verified inputs must cover the frozen 92 scans")
    out.mkdir(parents=True, exist_ok=False)
    all_rows = []
    for fold in range(5):
        path = local / "task1-folds" / f"fold-{fold}.json"
        native = read(path)
        crop, stored = held_out_crops(local, fold, path)
        original = predictions(local / "task1-isotropic" / f"fold-{fold}", 50).parent
        training = queue / "seed43" / f"fold-{fold}"
        first = completed_run(training, 25, ["--pretrained", str(local / "transfer-ct" / "checkpoint_final.pth"),
                                             "--initial-lr", "0.001"])
        second = completed_run(training, 50, ["--resume", str(first / "best.json"), "--resume-lr", "0.0005"])
        models = [load_predictor(run) for run in (original, second)]
        donor_dir = transfer_run(local, fold) / "best-at-epoch-50"
        fold_result = []
        for entry in native["1"]["val"]:
            cool_if_needed()
            name = Path(entry["label"]).stem
            image = sitk.ReadImage(str(Path(crop["root"]) / stored[name]["image"]))
            reference = sitk.ReadImage(str(Path(native["root"]) / entry["label"]))
            truth = sitk.GetArrayFromImage(reference) == 1
            offset = crop["crop_offsets"][name]
            size = image.GetSize()
            if not image.IsSameImageGeometryAs(sitk.RegionOfInterest(reference, size, offset)):
                raise ValueError("Saved crop geometry differs from the native reference")
            region = tuple(slice(a, a + n) for a, n in zip(offset[::-1], size[::-1], strict=True))
            spacing = reference.GetSpacing()[::-1]
            a, b = [infer(model, image, probabilities=True)[1] for model in models]
            probability = (a + b) * .5
            labels = probability.argmax(axis=0)
            ensemble = np.zeros(truth.shape, dtype=bool)
            ensemble[region] = labels == 1
            donor = mask(donor_dir / f"{name}.mha", reference)
            if score(donor, truth, spacing) != transfer[name]["donor"]:
                raise ValueError("Transfer mask differs from its verified score")
            base = boundary_mask(ensemble, donor, spacing)
            baseline = score(base, truth, spacing)
            if baseline != seed[name]["rescued_ensemble"]:
                raise ValueError("Ensemble rescue does not match the verified seed replay")
            added = np.zeros(truth.shape, dtype=bool)
            added[region] = soft_proposal(probability, labels, base[region], spacing)
            improved = score(base | added, truth, spacing)
            fp = float(np.count_nonzero(added & ~truth) * np.prod(spacing) / 1000)
            joint = (frozen[name]["isotropic50"]["dice"] == 0 and transfer[name]["boundary"]["dice"] == 0
                     and boundary[name]["boundary"]["dice"] == 0)
            reference_prob = probability[1][truth[region]]
            p95 = float(np.quantile(reference_prob, .95)) if joint and reference_prob.size else None
            fold_result.append(dict(case=name, fold=fold, baseline=baseline, candidate=improved,
                                    added_fp=fp, joint=joint, reference_p95=p95))
        write_json(out / f"fold-{fold}.json", fold_result)
        all_rows.extend(fold_result)
        del models
        torch.cuda.empty_cache()
        print(f"Verified soft-focus comparison on fold {fold}", flush=True)
    if len(all_rows) != 92 or {row["case"] for row in all_rows} != frozen.keys():
        raise ValueError("Soft-focus coverage differs from the frozen cohort")
    (out / "results.md").write_text(report(all_rows), encoding="utf-8")


def report(rows):
    joint = [row for row in rows if row["joint"]]
    recovered = [row for row in joint if row["baseline"]["dice"] == 0 < row["candidate"]["dice"]]
    probabilities = [row["reference_p95"] for row in joint if row["reference_p95"] is not None]
    fp = [row["added_fp"] for row in rows]
    return "\n".join([
        "# Task 1 anatomy-constrained soft-focus test", "",
        "The base model averages seed-42 and seed-43 probabilities and applies the fixed standalone-transfer "
        "rescue. The candidate adds at most one component from the ensemble tumor probability map. "
        "Eligible voxels have tumor probability at least 0.25, lie within 10 mm of the predicted pancreas, "
        "and are outside the base mask. The component with the greatest probability mass must occupy at least "
        "0.25 mL. These settings were used in earlier PANTHER soft-focus research and were fixed for this replay.", "",
        f"Across {len(rows)} held-out scans, the new rule recovered {len(recovered)} additional cases from the "
        f"original subset of {len(joint)} joint misses. Added false-positive volume across the cohort averaged "
        f"{np.mean(fp):.2f} mL per scan (95th percentile {np.quantile(fp, .95):.2f}, {max(fp):.2f} maximum). "
        f"Added false positives on the recovered joint misses totaled "
        f"{sum(row['added_fp'] for row in recovered):.2f} mL.", "",
        f"The 95th-percentile ensemble tumor probabilities within the available reference crops for the joint "
        f"misses ranged from {min(probabilities):.4f} to {max(probabilities):.4f}. These reference scores were "
        "used only to diagnose the missed tumors after scoring.", "",
        "| Arm | Mean Dice before / after | Dice change [95% interval] | Misses | New misses | "
        "Recovered | Matched HD95 before / after (mm) | Finite pairs |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Fixed soft focus | {comparison(rows, 'baseline', 'candidate')} |", "",
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", required=True, type=Path)
    parser.add_argument("--queue", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.local, args.queue, args.out)
