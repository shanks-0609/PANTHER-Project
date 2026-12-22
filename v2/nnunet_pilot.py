"""Run one bounded nnU-Net 3D pilot and evaluate the unchanged Task 1 holdout."""
import argparse
import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import SimpleITK as sitk

from v2.data_audit import MANIFEST, load_split
from v2.metrics import summarize, tumor_metrics
from v2.nnunet_dataset import DATASET


def read_json(file):
    return json.loads(file.read_text(encoding="utf-8"))


def run(workspace):
    for setting, folder in (("raw", "raw"), ("preprocessed", "preprocessed"), ("results", "results")):
        os.environ[f"nnUNet_{setting}"] = str(workspace / folder)
    os.environ["nnUNet_compile"] = "false"
    os.environ["nnUNet_n_proc_DA"] = "0"

    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.run.run_training import get_trainer_from_args
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import outputs_to_host

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this laptop pilot")
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(2)
    split = read_json(workspace / "split.json")
    if split["split_sha256"] != hashlib.sha256(MANIFEST.read_bytes()).hexdigest():
        raise ValueError("The audited split changed after preparing the dataset")
    plans_dir = workspace / "preprocessed" / DATASET
    spec = read_json(plans_dir / "dataset.json")
    held_out = load_split(1, "val")
    trainer = get_trainer_from_args(DATASET, "3d_fullres", "all",
                                    plans_identifier="Panther5GB", device=torch.device("cuda"))
    trainer.num_epochs = 1
    trainer.num_iterations_per_epoch = split["training_count"]
    # Internal training-patch check only. The published metrics use the 19 full held-out volumes.
    trainer.num_val_iterations_per_epoch = 1
    trainer.on_train_start()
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
    with torch.no_grad():
        trainer.on_validation_epoch_start()
        diagnostic = trainer.validation_step(next(trainer.dataloader_val))
        trainer.on_validation_epoch_end(outputs_to_host([diagnostic]))
    trainer.on_epoch_end()
    trainer.on_train_end()
    training = {
        "nnunet_version": version("nnunetv2"),
        "train_seconds": training_seconds,
        "training_updates": trainer.num_iterations_per_epoch,
        "patch_size_zyx": list(trainer.configuration_manager.patch_size),
        "batch_size": trainer.batch_size,
        "cuda_peak_training_reserved_mib": peak_training_reserved,
        "split": split,
    }
    (workspace / "training.json").write_text(json.dumps(training, indent=2), encoding="utf-8")
    print(training, flush=True)

    trainer.set_deep_supervision_enabled(False)
    predictor = nnUNetPredictor(use_mirroring=False, perform_everything_on_device=False,
                               allow_tqdm=False, device=torch.device("cuda"))
    predictor.manual_initialization(trainer.network, trainer.plans_manager,
                                    trainer.configuration_manager, [trainer.network.state_dict()],
                                    spec, "nnUNetTrainer", None)
    out = workspace / "predictions"
    out.mkdir(exist_ok=False)
    rows = []
    validation_started = perf_counter()
    for index, case in enumerate(held_out, 1):
        case_id = Path(case["label"]).stem
        stem = out / case_id
        predictor.predict_from_files_sequential([[case["image"]]], [str(stem)])
        prediction = sitk.ReadImage(str(stem.with_suffix(".mha")))
        reference = sitk.ReadImage(case["label"])
        if not prediction.IsSameImageGeometryAs(reference):
            raise ValueError(f"Native export geometry mismatch for {case_id}")
        prediction_values = sitk.GetArrayViewFromImage(prediction)
        if not np.isin(np.unique(prediction_values), (0, 1, 2)).all():
            raise ValueError(f"Unexpected predicted labels for {case_id}")
        rows.append(dict(case=case_id, **tumor_metrics(
            prediction_values, sitk.GetArrayViewFromImage(reference), reference.GetSpacing()[::-1])))
        print(f"Evaluated held-out scan {index}/{len(held_out)}", flush=True)
    record = dict(training, validation_seconds=perf_counter() - validation_started,
                  summary=summarize(rows), cases=rows)
    (workspace / "results.json").write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    print(record["summary"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    run(parser.parse_args().workspace.resolve())
