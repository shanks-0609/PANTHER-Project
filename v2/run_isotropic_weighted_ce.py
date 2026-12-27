"""Test double tumor cross-entropy weight during the fixed 1 mm continuation."""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from v2.nnunet_pilot import write_json
from v2.pool_isotropic_crop import comparison, load_folds, read
from v2.pool_resenc_transfer import transfer_run
from v2.score_additive_tumor_rescue import score
from v2.score_isotropic_continuation import experiment
from v2.score_isotropic_remaining_misses import fold_rows
from v2.score_isotropic_union import mask, predictions
from v2.validate_resenc_external import boundary_mask


FOLDS = (3, 4, 0)
ARMS = {"candidate": "Weighted tumor cross-entropy", "rescued": "Weighted + fixed transfer rescue"}


def train(local, root, artifacts, fold):
    if shutil.disk_usage(artifacts).free < 5 * 1024**3:
        raise OSError("Fewer than 5 GiB free for the next continuation")
    workspace = local / f"nnunet-cropfold{fold}"
    spacing = local / "task1-isotropic" / f"fold-{fold}"
    initial = predictions(spacing, 25).parent / "best.json"
    standard = read(predictions(spacing, 50).parent / "best.json")
    log = root / f"fold-{fold}.log"
    args = [sys.executable, "-u", "-m", "v2.nnunet_pilot", str(workspace),
            "--split-manifest", str(workspace / "crop_split.json"),
            "--plans-identifier", "PantherCropTransfer1mm", "--seed", "42",
            "--tumor-ce-weight", "2", "--resume", str(initial), "--resume-lr", "0.0005",
            "--epochs", "50", "--final-only", "--experiment-root", str(artifacts)]
    with log.open("x", encoding="utf-8") as stream:
        subprocess.run(args, cwd=local.parent.parent, stdout=stream, stderr=subprocess.STDOUT, check=True)
    candidate = experiment(log)
    best = read(candidate / "best.json")
    matched = ("split", "starting_lr", "completed_before", "plans_identifier", "patch_size_zyx", "resumed_from")
    if (any(best[k] != standard[k] for k in matched) or best["completed_before"] != 25
            or best["epoch"] != read(candidate / "completion.json")["epochs"] or best["epoch"] != 50
            or best["tumor_ce_weight"] != 2 or not best["final_only"] or best["training_seed"] != 42):
        raise ValueError("Weighted continuation differs from the matched protocol")
    return candidate


def assess(local, run, fold, cases, incumbent, archived, live):
    manifest = read(local / "task1-folds" / f"fold-{fold}.json")
    early = predictions(local / "task1-isotropic" / f"fold-{fold}", 50)
    donor = transfer_run(local, fold) / "best-at-epoch-50"
    current = {row["case"]: row for row in read(run / "best.json")["cases"]}
    rows = []
    for entry in manifest["1"]["val"]:
        label = Path(entry["label"])
        name = label.stem
        reference = sitk.ReadImage(str(Path(manifest["root"]) / label))
        truth = sitk.GetArrayFromImage(reference) == 1
        spacing = reference.GetSpacing()[::-1]
        standard = mask(early / label.name, reference)
        candidate = mask(run / "best-at-epoch-50" / label.name, reference)
        donor_mask = mask(donor / label.name, reference)
        if not truth.any() or score(donor_mask, truth, spacing) != archived[name]["donor"]:
            raise ValueError("Reference or transfer output differs from its verified score")
        normal = score(standard, truth, spacing)
        weighted = score(candidate, truth, spacing)
        if (not np.isclose(normal["dice"], cases[name]["isotropic50"]["dice"], atol=1e-12, rtol=0)
                or not np.isclose(weighted["dice"], current[name]["dice"], atol=1e-12, rtol=0)):
            raise ValueError("Saved checkpoint masks disagree with their hold-out scores")
        rescued = boundary_mask(candidate, donor_mask, spacing)
        row = dict(case=name, fold=fold, baseline=normal, candidate=weighted,
                   rescued=score(rescued, truth, spacing), prior_rescue=incumbent[name],
                   joint=normal["dice"] == 0 and archived[name]["boundary"]["dice"] == 0
                   and live[name]["boundary"]["dice"] == 0)
        for arm, pred in (("candidate", candidate), ("rescued", rescued)):
            row[f"{arm}_fp"] = float(np.count_nonzero(pred & ~standard & ~truth) * np.prod(spacing) / 1000)
        rows.append(row)
    if {row["case"] for row in rows} != current.keys() or len(rows) != len(current):
        raise ValueError("Weighted fold coverage differs")
    return rows


def report(rows):
    joint = [row for row in rows if row["joint"]]
    folds = sorted({row["fold"] for row in rows})
    text = [
        "# Task 1 tumor-weighted 1 mm continuation", "",
        f"Completed folds {', '.join(map(str, folds))} ({len(rows)} held-out internal scans). "
        "The weighted model and original 1 mm model start from the same epoch-25 checkpoint "
        "and train 25 more epochs. The weighted arm doubles class-1 cross-entropy weight and keeps the "
        "Dice loss unchanged. Folds 3 and 4 contain the remaining misses and were selected retrospectively. "
        "Fold 0 provides a comparison on additional held-out scans.", "",
        f"The completed folds cover {len(joint)}/3 joint misses. Added false positives are relative to "
        "the original unrescued 1 mm epoch-50 mask. Recoveries here mean any reference overlap.", "",
        "| Arm | Mean Dice before / after | Dice change [95% interval] | Misses | New misses | Recovered | "
        "Matched HD95 before / after (mm) | Finite pairs | Joint misses recovered | Added FP (mL/scan) | "
        "Added FP on recovered joint misses (mL) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, label in ARMS.items():
        recovered = [row for row in joint if row[arm]["dice"] > 0]
        key = f"{arm}_fp"
        text.append(f"| {label} | {comparison(rows, 'baseline', arm)} | {len(recovered)}/{len(joint)} | "
                    f"{np.mean([row[key] for row in rows]):.2f} | {sum(row[key] for row in recovered):.2f} |")
    text.extend(["", "Comparing the weighted rescued arm against the existing standalone-transfer rescue "
                 "on the same scans gives the following paired result.", "",
                 "| Comparison | Mean Dice before / after | Dice change [95% interval] | Misses | New misses | "
                 "Recovered | Matched HD95 before / after (mm) | Finite pairs |",
                 "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                 f"| Existing rescue / weighted rescue | {comparison(rows, 'prior_rescue', 'rescued')} |"])
    return "\n".join(text) + "\n"


def run(local, queue, out, artifacts):
    frozen = {row["case"]: row for row in load_folds(local, 4)}
    expected = {fold: {case for case, row in frozen.items() if row["fold"] == fold} for fold in range(5)}
    archived = fold_rows(queue / "archived-transfer", expected)
    live = fold_rows(queue / "boundary", expected)
    if archived.keys() != frozen.keys() or live.keys() != frozen.keys():
        raise ValueError("Missing verified donor audit")
    incumbent = {case: row["boundary"] for case, row in archived.items()}
    artifacts.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for fold in FOLDS:
        print(f"Starting tumor-weighted continuation on fold {fold}", flush=True)
        candidate = train(local, out, artifacts, fold)
        completed = assess(local, candidate, fold, frozen, incumbent, archived, live)
        if {row["case"] for row in completed} != expected[fold]:
            raise ValueError("Unexpected frozen fold membership")
        write_json(out / f"fold-{fold}.json", completed)
        rows.extend(completed)
        staged = out / "results.tmp"
        staged.write_text(report(rows), encoding="utf-8")
        staged.replace(out / "results.md")
        print(f"Verified tumor-weighted fold {fold}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, required=True)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    args = parser.parse_args()
    run(args.local.resolve(strict=True), args.queue, args.out, args.artifacts)
