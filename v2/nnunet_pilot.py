"""Run bounded nnU-Net 3D training and score the unchanged Task 1 holdout."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from time import perf_counter, sleep

import numpy as np
import SimpleITK as sitk

from v2.data_audit import MANIFEST, load_split
from v2.metrics import summarize, tumor_metrics
from v2.nnunet_dataset import DATASET


def read_json(file):
    return json.loads(file.read_text(encoding="utf-8"))


def write_json(file, record):
    staged = file.with_suffix(".tmp")
    staged.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    staged.replace(file)


def cool_if_needed():
    """Apply the laptop experiment's conservative between-epoch temperature rule."""
    def temperature():
        command = ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"]
        return float(subprocess.check_output(command, text=True, timeout=10).splitlines()[0])

    current = temperature()
    if current < 80:
        return 0.
    started = perf_counter()
    print(f"GPU is {current:.1f} C. Waiting for 75 C before the next epoch.", flush=True)
    while current > 75:
        if perf_counter() - started > 300:
            raise RuntimeError("GPU did not cool to 75 C within five minutes")
        sleep(10)
        current = temperature()
    return perf_counter() - started


def score_holdout(predictor, cases, out, crop_offsets=None):
    inputs = [[case["image"]] for case in cases]
    predictor.predict_from_files_sequential(inputs, str(out))
    rows = []
    for case in cases:
        case_id = Path(case["label"]).stem
        prediction = sitk.ReadImage(str(out / f"{case_id}.mha"))
        reference = sitk.ReadImage(case["label"])
        if crop_offsets and case_id in crop_offsets:
            offset = crop_offsets[case_id]
            crop_grid = sitk.RegionOfInterest(reference, prediction.GetSize(), offset)
            if not prediction.IsSameImageGeometryAs(crop_grid):
                raise ValueError(f"Crop geometry mismatch for {case_id}")
            full_grid = sitk.Image(reference.GetSize(), prediction.GetPixelID())
            full_grid.CopyInformation(reference)
            prediction = sitk.Paste(full_grid, prediction, prediction.GetSize(),
                                    destinationIndex=offset)
            sitk.WriteImage(prediction, str(out / f"{case_id}.mha"), True)
        if not prediction.IsSameImageGeometryAs(reference):
            raise ValueError(f"Native export geometry mismatch for {case_id}")
        values = sitk.GetArrayViewFromImage(prediction)
        if not np.isin(np.unique(values), (0, 1, 2)).all():
            raise ValueError(f"Unexpected predicted labels for {case_id}")
        rows.append(dict(case=case_id, **tumor_metrics(
            values, sitk.GetArrayViewFromImage(reference), reference.GetSpacing()[::-1])))
    return rows


def weight_smaller_tumors(loader, manifest, native_manifest):
    crop_config = read_json(manifest)
    if crop_config.get("source_fold_sha256") != hashlib.sha256(native_manifest.read_bytes()).hexdigest():
        raise ValueError("Native size measurements must use the crop's source training fold")
    volumes = {}
    for row in load_split(1, "train", manifest=native_manifest):
        mask = sitk.ReadImage(row["label"])
        voxels = np.count_nonzero(sitk.GetArrayViewFromImage(mask) == 1)
        volumes[Path(row["label"]).stem] = voxels * float(np.prod(mask.GetSpacing())) / 1000
    if set(volumes) != set(loader.indices) or any(v <= 0 for v in volumes.values()):
        raise ValueError("Training tumor size table does not match the sampling pool")
    cutoff = float(np.median(list(volumes.values())))
    weights = np.array([2.0 if volumes[key] <= cutoff else 1.0 for key in loader.indices])
    loader.sampling_probabilities = weights / weights.sum()
    print(f"Small-tumor sampling: training-only median {cutoff:.2f} mL, "
          f"{np.count_nonzero(weights == 2):d}/{len(weights):d} cases at double weight.", flush=True)
    return cutoff


def run(workspace, epochs, resume=None, target_dice=None, min_epoch=1, patience=None,
        tumor_centered=False, max_zero_overlap=None, manifest=MANIFEST, final_only=False,
        size_manifest=None, resume_lr=None, plans_identifier="Panther5GB", pretrained=None,
        initial_lr=None):
    experiment = Path(mkdtemp(prefix=f"experiment-{epochs}-", dir=workspace))
    print(f"Experiment directory: {experiment}", flush=True)
    os.environ["nnUNet_raw"] = str(workspace / "raw")
    os.environ["nnUNet_preprocessed"] = str(workspace / "preprocessed")
    os.environ["nnUNet_results"] = str(experiment / "models")
    os.environ["nnUNet_compile"] = "false"
    os.environ["nnUNet_n_proc_DA"] = "0"

    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.run.run_training import get_trainer_from_args
    from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import outputs_to_host
    from nnunetv2.utilities.checkpoints import load_checkpoint_file

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this laptop experiment")
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(2)
    split = read_json(workspace / "split.json")
    if split["split_sha256"] != hashlib.sha256(manifest.read_bytes()).hexdigest():
        raise ValueError("The audited split changed after preparing the dataset")
    spec = read_json(workspace / "preprocessed" / DATASET / "dataset.json")
    held_out = load_split(1, "val", manifest=manifest)
    if len(held_out) != split["held_out_count"]:
        raise ValueError("Held-out case count changed after preparation")
    crop_offsets = read_json(manifest).get("crop_offsets")
    trainer = get_trainer_from_args(DATASET, "3d_fullres", "all",
                                    plans_identifier=plans_identifier, device=torch.device("cuda"))
    trainer.num_epochs = epochs
    trainer.num_iterations_per_epoch = split["training_count"]
    trainer.num_val_iterations_per_epoch = 1
    if initial_lr is not None:
        trainer.initial_lr = initial_lr
    trainer.on_train_start()
    if pretrained:
        from nnunetv2.run.load_pretrained_weights import load_pretrained_weights

        load_pretrained_weights(trainer.network, str(pretrained))
    size_cutoff = None
    if size_manifest:
        size_cutoff = weight_smaller_tumors(trainer.dataloader_train.data_loader, manifest, size_manifest)
    if tumor_centered:
        # This pilot uses a single-threaded augmenter, so its training loader is local.
        # Keep random patches unchanged. Only foreground-forced crops select tumor.
        training_loader = trainer.dataloader_train.data_loader
        original_get_bbox = training_loader.get_bbox
        tumor_class = spec["labels"]["tumor"]

        def tumor_bbox(identifier, data_shape, force_fg, overwrite_class=None, verbose=False):
            selected = tumor_class if force_fg else overwrite_class
            return original_get_bbox(identifier, data_shape, force_fg, selected, verbose)

        training_loader.get_bbox = tumor_bbox
    completed_before = 0
    starting_lr = trainer.initial_lr
    previous = None
    if resume:
        previous = read_json(resume)
        if previous["split"] != split:
            raise ValueError("Resume checkpoint belongs to another split")
        checkpoint = load_checkpoint_file(previous["checkpoint"], map_location="cpu")
        completed_before = checkpoint["current_epoch"]
        if completed_before != previous["epoch"] or completed_before >= epochs:
            raise ValueError("Checkpoint epoch must match the resume report and precede the new cap")
        if not checkpoint.get("optimizer_state") or not checkpoint.get("grad_scaler_state"):
            raise ValueError("Checkpoint lacks optimizer or CUDA scaler state")
        trainer.load_checkpoint(checkpoint)
        del checkpoint
        starting_lr = trainer.optimizer.param_groups[0]["lr"]
        if resume_lr is not None:
            starting_lr = resume_lr

        class ContinuationSchedule(PolyLRScheduler):
            def step(self, current_step=None):
                offset = 0 if current_step is None else current_step - completed_before
                super().step(offset)

        trainer.lr_scheduler = ContinuationSchedule(
            trainer.optimizer, starting_lr, epochs - completed_before)
        print(f"Restored epoch {completed_before} model, optimizer and scaler. "
              f"Continuing at epoch {completed_before + 1}, initial LR {starting_lr:.6f}.", flush=True)
    config = {
        "nnunet_version": version("nnunetv2"),
        "training_updates_per_epoch": trainer.num_iterations_per_epoch,
        "patch_size_zyx": list(trainer.configuration_manager.patch_size),
        "batch_size": trainer.batch_size,
        "planned_epochs": epochs,
        "split": split,
        "completed_before": completed_before,
        "starting_lr": starting_lr,
        "plans_identifier": plans_identifier,
        "pretrained": str(pretrained) if pretrained else None,
        "resumed_from": str(resume.resolve()) if resume else None,
        "target_dice": target_dice,
        "minimum_epoch_before_early_stop": min_epoch,
        "patience": patience,
        "tumor_centered_foreground": tumor_centered,
        "max_zero_overlap_for_selection": max_zero_overlap,
        "final_only": final_only,
        "small_tumor_median_ml": size_cutoff,
    }
    write_json(experiment / "config.json", config)

    predictor = nnUNetPredictor(use_mirroring=False, perform_everything_on_device=False,
                               allow_tqdm=False, device=torch.device("cuda"))
    best_dice = previous["summary"]["dice"] if previous and not final_only else -1.
    best_epoch = completed_before
    if previous and not final_only:
        write_json(experiment / "best.json", previous)
    run_started = perf_counter()
    stop_reason = "epoch cap"
    for epoch in range(completed_before + 1, epochs + 1):
        cooling_seconds = cool_if_needed()
        trainer.set_deep_supervision_enabled(True)
        trainer.on_epoch_start()
        trainer.on_train_epoch_start()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        outputs = [trainer.train_step(next(trainer.dataloader_train))
                   for _ in range(trainer.num_iterations_per_epoch)]
        torch.cuda.synchronize()
        training_seconds = perf_counter() - started
        peak_training_reserved = round(torch.cuda.max_memory_reserved() / 2**20)
        trainer.on_train_epoch_end(outputs_to_host(outputs))
        # Only the official held-out score below selects our reported checkpoint.
        with torch.no_grad():
            trainer.on_validation_epoch_start()
            diagnostic = trainer.validation_step(next(trainer.dataloader_val))
            trainer.on_validation_epoch_end(outputs_to_host([diagnostic]))

        if final_only and epoch < epochs:
            trainer.on_epoch_end()
            record = dict(epoch=epoch, train_seconds=training_seconds,
                          cooling_seconds=cooling_seconds,
                          cuda_peak_training_reserved_mib=peak_training_reserved)
            with (experiment / "epochs.jsonl").open("a", encoding="utf-8") as history:
                print(json.dumps(record, allow_nan=False), file=history)
            print(f"Training epoch {epoch}/{epochs}: {json.dumps(record)}", flush=True)
            continue

        trainer.set_deep_supervision_enabled(False)
        predictor.manual_initialization(trainer.network, trainer.plans_manager,
                                        trainer.configuration_manager, [trainer.network.state_dict()],
                                        spec, "nnUNetTrainer", None)
        with TemporaryDirectory(prefix="held-out-", dir=experiment) as scratch:
            temporary = Path(scratch)
            started = perf_counter()
            rows = score_holdout(predictor, held_out, temporary, crop_offsets)
            record = dict(epoch=epoch, train_seconds=training_seconds,
                          validation_seconds=perf_counter() - started,
                          cooling_seconds=cooling_seconds, summary=summarize(rows),
                          zero_overlap_cases=sum(row["dice"] == 0 for row in rows),
                          cuda_peak_training_reserved_mib=peak_training_reserved)
            within_miss_budget = max_zero_overlap is None or record["zero_overlap_cases"] <= max_zero_overlap
            if record["summary"]["dice"] > best_dice and within_miss_budget:
                best_dice = record["summary"]["dice"]
                best_epoch = epoch
                stored = experiment / f"best-at-epoch-{epoch:02d}"
                shutil.copytree(temporary, stored)
                checkpoint = Path(trainer.output_folder) / f"holdout_best_epoch_{epoch:02d}.safetensors"
                trainer.save_checkpoint(str(checkpoint))
                write_json(experiment / "best.json",
                           dict(config, **record, checkpoint=str(checkpoint), cases=rows))
        trainer.on_epoch_end()
        with (experiment / "epochs.jsonl").open("a", encoding="utf-8") as history:
            print(json.dumps(record, allow_nan=False), file=history)
        print(f"Holdout epoch {epoch}/{epochs}: {json.dumps(record, allow_nan=False)}", flush=True)
        if epoch % 5 == 0:
            trainer.current_epoch -= 1
            try:
                trainer.save_checkpoint(str(Path(trainer.output_folder) / "continuation_progress.safetensors"))
                write_json(experiment / "progress.json",
                           dict(config, **record, checkpoint=str(
                               Path(trainer.output_folder) / "continuation_progress.safetensors"), cases=rows))
            finally:
                trainer.current_epoch += 1
        if epoch >= min_epoch:
            if target_dice is not None and best_dice >= target_dice:
                stop_reason = "target Dice reached"
                break
            if patience is not None and epoch - best_epoch >= patience:
                stop_reason = f"no improvement for {patience} epochs"
                break

    trainer.on_train_end()
    write_json(experiment / "completion.json",
               dict(epochs=epoch, completed_before=completed_before, stop_reason=stop_reason,
                    elapsed_seconds=perf_counter() - run_started))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--resume", type=Path, help="An experiment best.json with a resumable checkpoint")
    parser.add_argument("--target-dice", type=float)
    parser.add_argument("--min-epoch", type=int, default=1)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--tumor-centered", action="store_true",
                        help="Center foreground-forced training crops on tumor voxels")
    parser.add_argument("--max-zero-overlap", type=int,
                        help="Require this many or fewer zero-overlap scans when promoting a checkpoint")
    parser.add_argument("--split-manifest", type=Path, default=MANIFEST)
    parser.add_argument("--small-tumor-size-manifest", type=Path,
                        help="Double the sampling weight of cases at or below the native training tumor-volume median")
    parser.add_argument("--resume-lr", type=float, help="Starting learning rate for a continuation")
    parser.add_argument("--plans-identifier", default="Panther5GB")
    parser.add_argument("--pretrained", type=Path, help="Initialize matching non-head tensors from a checkpoint")
    parser.add_argument("--initial-lr", type=float, help="Starting learning rate for a fresh optimizer")
    parser.add_argument("--final-only", action="store_true",
                        help="Evaluate the held-out scans once, at the fixed final epoch")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if not 1 <= args.min_epoch <= args.epochs:
        parser.error("--min-epoch must be positive and no greater than the cap")
    if args.patience is not None and args.patience < 1:
        parser.error("--patience must be positive")
    if args.target_dice is not None and not 0 < args.target_dice <= 1:
        parser.error("--target-dice must be in (0, 1]")
    if args.max_zero_overlap is not None and args.max_zero_overlap < 0:
        parser.error("--max-zero-overlap must be nonnegative")
    if args.final_only and any((args.target_dice, args.patience, args.max_zero_overlap is not None)):
        parser.error("--final-only is for fixed-duration runs without holdout-based selection")
    if args.resume_lr is not None and (not args.resume or not np.isfinite(args.resume_lr) or args.resume_lr <= 0):
        parser.error("--resume-lr requires --resume and a finite positive learning rate")
    if args.pretrained and (args.resume or not args.pretrained.is_file()):
        parser.error("--pretrained requires an existing checkpoint and a fresh optimizer")
    if args.initial_lr is not None and (args.resume or not np.isfinite(args.initial_lr) or args.initial_lr <= 0):
        parser.error("--initial-lr requires a fresh optimizer and a finite positive learning rate")
    run(args.workspace.resolve(), args.epochs, args.resume, args.target_dice,
        args.min_epoch, args.patience, args.tumor_centered, args.max_zero_overlap,
        args.split_manifest.resolve(), args.final_only, args.small_tumor_size_manifest, args.resume_lr,
        args.plans_identifier, args.pretrained, args.initial_lr)
