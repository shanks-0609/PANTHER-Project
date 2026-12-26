"""Test an isotropic Task 1 crop plan against the fixed anisotropic transfer recipe."""
import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from v2.nnunet_dataset import DATASET
from v2.nnunet_pilot import cool_if_needed, read_json, write_json
from v2.prepare_isotropic_crop import ISOTROPIC, SOURCE, prepare, preprocess

PATCHES = ((192, 128, 160), (160, 128, 160), (160, 96, 160), (128, 96, 128))


def probe(workspace, out):
    """Use the real training loader and optimizer for a short GPU fit check."""
    import torch

    torch.set_num_threads(2)
    cool_if_needed()
    with TemporaryDirectory(prefix="isotropic-gpu-probe-", dir=out) as scratch:
        os.environ.update(nnUNet_raw=str(workspace / "raw"), nnUNet_preprocessed=str(workspace / "preprocessed"),
                          nnUNet_results=scratch, nnUNet_compile="false", nnUNet_n_proc_DA="0")
        from nnunetv2.run.run_training import get_trainer_from_args

        trainer = get_trainer_from_args(DATASET, "3d_fullres", "all", plans_identifier=ISOTROPIC,
                                        device=torch.device("cuda"))
        trainer.num_epochs = 1
        trainer.on_train_start()
        try:
            torch.cuda.reset_peak_memory_stats()
            for _ in range(3):
                trainer.train_step(next(trainer.dataloader_train))
            torch.cuda.synchronize()
        except torch.cuda.OutOfMemoryError:
            return 42
        peak = round(torch.cuda.max_memory_reserved() / 2**20)
        capacity = round(torch.cuda.get_device_properties(0).total_memory / 2**20)
        print(f"Peak reserved {peak} MiB of {capacity} MiB", flush=True)
        return 0 if capacity - peak >= 512 else 42


def choose_patch(workspace, out, plans_path, candidates):
    plan = read_json(plans_path)
    for patch in candidates:
        plan["configurations"]["3d_fullres"]["patch_size"] = list(patch)
        write_json(plans_path, plan)
        print(f"Testing isotropic patch {patch}", flush=True)
        with (out / "gpu-probe.log").open("a", encoding="utf-8") as log:
            print(f"Patch {patch}", file=log, flush=True)
            attempt = subprocess.run([sys.executable, "-u", "-m", "v2.run_isotropic_crop", str(workspace),
                                      "--out", str(out), "--probe"], stdout=log, stderr=subprocess.STDOUT)
        if attempt.returncode == 0:
            return patch
        if attempt.returncode != 42:
            raise RuntimeError("Isotropic patch check failed. See gpu-probe.log.")
    raise RuntimeError("No candidate isotropic patch fit with the requested GPU reserve.")


def train(workspace, out, epoch, options):
    log = out / f"epoch-{epoch}.log"
    if not log.exists():
        with log.open("x", encoding="utf-8") as stream, log.with_suffix(".err.log").open("x", encoding="utf-8") as err:
            subprocess.run([sys.executable, "-u", "-m", "v2.nnunet_pilot", str(workspace), "--split-manifest",
                            str(workspace / "crop_split.json"), "--plans-identifier", ISOTROPIC, "--epochs", str(epoch),
                            "--final-only", *options], stdout=stream, stderr=err, check=True)
    prefix = "Experiment directory: "
    runs = [Path(line.removeprefix(prefix)) for line in log.read_text(encoding="utf-8").splitlines()
            if line.startswith(prefix)]
    if len(runs) != 1 or read_json(runs[0] / "completion.json")["epochs"] != epoch:
        raise ValueError(f"Expected one completed training run at epoch {epoch}")
    return runs[0]


def compare(candidate, baseline, patch, out):
    from v2.score_resenc_continuation import compare as compare_cases

    original = {row["case"]: row for row in read_json(baseline / "best.json")["cases"]}
    revised = {row["case"]: row for row in read_json(candidate / "best.json")["cases"]}
    if (not 18 <= len(original) <= 19 or original.keys() != revised.keys()
            or read_json(candidate / "best.json")["split"] != read_json(baseline / "best.json")["split"]):
        raise ValueError("Isotropic and anisotropic runs must use exactly the same crop fold")
    report = compare_cases(original, revised, .0)
    report["expand"] = report["dice_change"] > 0 and report["new_misses"] == 0
    report["patch_zyx"] = list(patch)
    write_json(out / "summary.json", report)
    distance_a, distance_b = report["old_matched_hd95"], report["new_matched_hd95"]
    distance = f"{distance_a:.2f} to {distance_b:.2f} mm" if distance_a is not None else "unavailable"
    text = [
        "# Task 1 1 mm spacing comparison", "",
        "Both runs used the same CT initialization, fold, crop method and 25+25 epoch schedule. "
        "The isotropic patch size was chosen by a GPU fit check before training. The changed physical "
        "patch dimensions are part of this comparison.", "",
        f"- Isotropic patch (z, y, x): {patch} mm. Original physical patch: 192 x 114 x 152 mm.",
        f"- Mean tumor Dice: {report['baseline']['dice']:.5f} to {report['candidate']['dice']:.5f}.",
        f"- New misses: {report['new_misses']}. Recovered misses: {report['recovered_misses']}.",
        f"- Paired HD95: {distance} across {report['matched_hd95_pairs']}/{len(original)} scans.",
        f"- Expansion rule met: {'yes' if report['expand'] else 'no'}.",
    ]
    (out / "results.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline-run", type=Path)
    parser.add_argument("--pretrained", type=Path)
    parser.add_argument("--fixed-patch-zyx", nargs=3, type=int,
                        help="Reuse a tested patch from the pilot on additional folds")
    parser.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    workspace, out = args.workspace.resolve(strict=True), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.probe:
        sys.exit(probe(workspace, out))
    if not args.baseline_run or not args.pretrained:
        parser.error("--baseline-run and --pretrained are required")
    baseline = read_json(args.baseline_run / "best.json")
    initial = read_json(Path(baseline["resumed_from"]))
    checkpoint = args.pretrained.resolve(strict=True)
    if (baseline["epoch"] != 50 or baseline["plans_identifier"] != SOURCE
            or initial["epoch"] != 25 or initial["starting_lr"] != .001 or baseline["starting_lr"] != .0005
            or Path(initial["pretrained"]).resolve() != checkpoint):
        raise ValueError("Baseline does not match the requested CT checkpoint and 25+25 schedule")
    dataset = workspace / "preprocessed" / DATASET
    plans_path = dataset / f"{ISOTROPIC}.json"
    if not plans_path.exists():
        prepare(workspace, PATCHES[0])
    processed = dataset / f"{ISOTROPIC}_3d_fullres"
    if not processed.exists():
        preprocess(workspace)
    from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class

    actual = set(infer_dataset_class(str(processed)).get_identifiers(str(processed)))
    source_data = read_json(dataset / f"{SOURCE}.json")["configurations"]["3d_fullres"]["data_identifier"]
    source_dir = str(dataset / source_data)
    expected = set(infer_dataset_class(source_dir).get_identifiers(source_dir))
    if not expected or actual != expected:
        raise ValueError("Isotropic preprocessing must cover all original crop training cases")
    selected = out / "patch.json"
    if selected.exists():
        patch = tuple(read_json(selected)["patch_zyx"])
    else:
        candidates = PATCHES
        if args.fixed_patch_zyx:
            fixed_patch = tuple(args.fixed_patch_zyx)
            if fixed_patch not in PATCHES:
                parser.error("--fixed-patch-zyx must be a tested pilot patch")
            candidates = (fixed_patch,)
        patch = choose_patch(workspace, out, plans_path, candidates)
        write_json(selected, {"patch_zyx": patch})
    first = train(workspace, out, 25, ["--pretrained", str(checkpoint), "--initial-lr", "0.001"])
    final = train(workspace, out, 50, ["--resume", str(first / "best.json"), "--resume-lr", "0.0005"])
    compare(final, args.baseline_run, patch, out)


if __name__ == "__main__":
    main()
