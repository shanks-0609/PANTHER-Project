"""Repeat the fixed 1 mm recipe with seed 43 and test a 50:50 probability ensemble."""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from v2.nnunet_pilot import cool_if_needed, write_json
from v2.pool_isotropic_crop import comparison, load_folds, read
from v2.pool_resenc_transfer import transfer_run
from v2.score_additive_tumor_rescue import score
from v2.score_isotropic_continuation import experiment
from v2.score_isotropic_inference_checks import held_out_crops
from v2.score_isotropic_union import mask, predictions
from v2.validate_resenc_external import boundary_mask, infer, load_predictor


def verified_training_run(run, epoch, options):
    best = read(run / "best.json")
    if (read(run / "completion.json")["epochs"] != epoch or best["epoch"] != epoch
            or best["training_seed"] != 43 or best["patch_size_zyx"] != [192, 128, 160]
            or best["plans_identifier"] != "PantherCropTransfer1mm" or not best["final_only"]
            or best["starting_lr"] != float(options[3])):
        raise ValueError("Seed repeat differs from the fixed training protocol")
    source_field = "pretrained" if epoch == 25 else "resumed_from"
    if Path(best[source_field]).resolve() != Path(options[1]).resolve():
        raise ValueError("Seed repeat checkpoint comes from another training run")
    return run


def train(project, local, artifacts, fold_dir, fold, epoch, options):
    logs = sorted(fold_dir.glob(f"epoch-{epoch}-attempt-*.log"))
    for log in logs:
        try:
            run = experiment(log)
        except ValueError:
            continue
        if (run / "completion.json").is_file():
            return verified_training_run(run, epoch, options)
    if shutil.disk_usage(artifacts).free < 12 * 1024**3:
        raise OSError("Seed repeat volume has fewer than 12 GiB free")
    workspace = local / f"nnunet-cropfold{fold}"
    log = fold_dir / f"epoch-{epoch}-attempt-{len(logs) + 1:02d}.log"
    args = [sys.executable, "-u", "-m", "v2.nnunet_pilot", str(workspace),
            "--split-manifest", str(workspace / "crop_split.json"), "--plans-identifier",
            "PantherCropTransfer1mm", "--epochs", str(epoch), "--seed", "43",
            "--final-only", "--experiment-root", str(artifacts), *options]
    with log.open("x", encoding="utf-8") as output:
        subprocess.run(args, cwd=project, stdout=output, stderr=subprocess.STDOUT, check=True)
    return verified_training_run(experiment(log), epoch, options)


def ensemble(local, fold, original, repeated, expected):
    import torch

    path = local / "task1-folds" / f"fold-{fold}.json"
    native = read(path)
    crop, crops = held_out_crops(local, fold, path)
    models = [load_predictor(run) for run in (original, repeated)]
    repeated_cases = {row["case"]: row for row in read(repeated / "best.json")["cases"]}
    rows = []
    donor_dir = transfer_run(local, fold) / "best-at-epoch-50"
    donor_replay = local / "away-2026-12-26" / "task1-replay-retry" / f"fold-{fold}.json"
    donor_scores = read(donor_replay)["cases"]
    for record in native["1"]["val"]:
        cool_if_needed()
        name = Path(record["label"]).stem
        image = sitk.ReadImage(str(Path(crop["root"]) / crops[name]["image"]))
        label = sitk.ReadImage(str(Path(native["root"]) / record["label"]))
        truth = sitk.GetArrayFromImage(label) == 1
        offset = crop["crop_offsets"][name]
        sizes = image.GetSize()
        reference_crop = sitk.RegionOfInterest(label, sizes, offset)
        if not image.IsSameImageGeometryAs(reference_crop) or not truth.any():
            raise ValueError("Crop and native reference geometry do not match")
        a, b = (infer(model, image, probabilities=True) for model in models)
        region = tuple(slice(lo, lo + length) for lo, length in zip(offset[::-1], sizes[::-1], strict=True))
        spacing = label.GetSpacing()[::-1]
        voxel_ml = float(np.prod(spacing)) / 1000
        scores = {}
        original_mask = np.zeros(truth.shape, dtype=bool)
        original_mask[region] = a[0] == 1
        for arm, labels in (("original", a[0]), ("repeat", b[0]),
                            ("ensemble", np.argmax(a[1] + b[1], axis=0))):
            prediction = np.zeros(truth.shape, dtype=bool)
            prediction[region] = labels == 1
            scores[arm] = score(prediction, truth, spacing)
            if arm != "original":
                scores[f"{arm}_added_fp"] = float(np.count_nonzero(prediction & ~original_mask & ~truth) * voxel_ml)
        if (not np.isclose(scores["original"]["dice"], expected[name]["isotropic50"]["dice"], atol=1e-12, rtol=0)
                or not np.isclose(scores["repeat"]["dice"], repeated_cases[name]["dice"], atol=1e-12, rtol=0)):
            raise ValueError("A seed replay differs from its fixed holdout score")
        donor = mask(donor_dir / f"{name}.mha", label)
        if score(donor, truth, spacing) != donor_scores[name]["transfer"]:
            raise ValueError("Archived transfer donor differs from the frozen replay")
        rescued = boundary_mask(prediction, donor, spacing)
        scores["rescued_ensemble"] = score(rescued, truth, spacing)
        scores["rescued_ensemble_added_fp"] = float(np.count_nonzero(rescued & ~original_mask & ~truth) * voxel_ml)
        added_fp = float(np.count_nonzero(rescued & ~prediction & ~truth) * voxel_ml)
        rows.append(dict(scores, case=name, fold=fold, rescue_fp_ml=added_fp))
    del models
    torch.cuda.empty_cache()
    if {row["case"] for row in rows} != repeated_cases.keys():
        raise ValueError("Unexpected seed-replay held-out cohort")
    return rows


def report(rows):
    folds = sorted({row["fold"] for row in rows})
    text = [
        "# Task 1 independent training seed and probability ensemble", "",
        f"This internal comparison covers {len(folds)}/5 folds ({len(rows)} scans). Both models use the same "
        "CT initialization, 1 mm spacing, patch, crop, fold, and fixed 25+25-epoch schedule. The second "
        "model changes the training seed from 42 to 43. The ensemble averages their class probabilities "
        "in the original crop before scoring the native-grid mask. A final arm applies the frozen "
        "disjoint-plus-3-mm rescue rule with the archived standalone full-volume transfer donor.", "",
        "| Candidate | Mean Dice before / after | Dice change [95% interval] | Misses | New misses | "
        "Recovered | Matched HD95 before / after (mm) | Finite pairs |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ("repeat", "ensemble"):
        text.append(f"| {arm.title()} | {comparison(rows, 'original', arm)} |")
    rescued = comparison(rows, "ensemble", "rescued_ensemble")
    text.extend([f"| Ensemble plus transfer rescue vs ensemble | {rescued} |", "",
                 f"Adding rescue to the ensemble contributes a mean of "
                 f"{np.mean([row['rescue_fp_ml'] for row in rows]):.2f} mL of false positives per scan."])
    return "\n".join(text) + "\n"


def run(local, out, artifacts, resume=False):
    os.environ["nnUNet_compile"] = "false"
    import torch

    torch.set_num_threads(2)
    project = local.parent.parent
    artifacts.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=resume)
    expected = {row["case"]: row for row in load_folds(local, 4)}
    rows = []
    for fold in range(5):
        fold_dir = out / f"fold-{fold}"
        fold_dir.mkdir(exist_ok=resume)
        complete = out / f"fold-{fold}.json"
        if resume and complete.is_file():
            verified = read(complete)
            expected_ids = {case for case, row in expected.items() if row["fold"] == fold}
            if ({row["case"] for row in verified} != expected_ids or len(verified) != len(expected_ids)
                    or any(row["fold"] != fold for row in verified)):
                raise ValueError("Existing seed comparison has a different held-out cohort")
            rows.extend(verified)
            continue
        original = predictions(local / "task1-isotropic" / f"fold-{fold}", 50).parent
        print(f"Starting seed-43 fold {fold}, epochs 1–25", flush=True)
        first = train(project, local, artifacts, fold_dir, fold, 25,
                      ["--pretrained", str(local / "transfer-ct" / "checkpoint_final.pth"), "--initial-lr", "0.001"])
        print(f"Continuing seed-43 fold {fold}, epochs 26–50", flush=True)
        final = train(project, local, artifacts, fold_dir, fold, 50,
                      ["--resume", str(first / "best.json"), "--resume-lr", "0.0005"])
        if read(original / "best.json")["split"] != read(final / "best.json")["split"]:
            raise ValueError("Seed repeat uses a different split")
        cohort = ensemble(local, fold, original, final, expected)
        write_json(out / f"fold-{fold}.json", cohort)
        rows.extend(cohort)
        staged = out / "results.tmp"
        staged.write_text(report(rows), encoding="utf-8")
        staged.replace(out / "results.md")
        print(f"Verified seed repeat and ensemble for fold {fold}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--resume", action="store_true", help="Reuse verified stages and preserve failed logs")
    args = parser.parse_args()
    run(args.local.resolve(strict=True), args.out, args.artifacts, args.resume)
