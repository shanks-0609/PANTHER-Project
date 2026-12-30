"""Derive and preprocess a 1 mm Task 1 crop plan without altering the source plan."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from v2.nnunet_dataset import DATASET

SOURCE = "PantherCropTransfer5GB"
ISOTROPIC = "PantherCropTransfer1mm"


def prepare(workspace, patch):
    dataset = workspace / "preprocessed" / DATASET
    plan = json.loads((dataset / f"{SOURCE}.json").read_text(encoding="utf-8-sig"))
    config = plan["configurations"]["3d_fullres"]
    if len(patch) != 3 or min(patch) < 32:
        raise ValueError("Expected three patch dimensions of at least 32")
    stride = np.prod(config["architecture"]["arch_kwargs"]["strides"], axis=0)
    if np.any(np.asarray(patch) % stride):
        raise ValueError(f"Patch dimensions must be explicit multiples of {stride.tolist()}")
    plan["plans_name"] = ISOTROPIC
    config["data_identifier"] = f"{ISOTROPIC}_3d_fullres"
    config["median_image_size_in_voxels"] = np.rint(
        np.asarray(config["median_image_size_in_voxels"]) * config["spacing"]
    ).astype(int).tolist()
    config["spacing"] = [1.0, 1.0, 1.0]
    config["patch_size"] = list(patch)
    target = dataset / f"{ISOTROPIC}.json"
    with target.open("x", encoding="utf-8") as stream:
        json.dump(plan, stream, indent=2)
    return target


def preprocess(workspace):
    environment = {
        **os.environ,
        "nnUNet_raw": str(workspace / "raw"),
        "nnUNet_preprocessed": str(workspace / "preprocessed"),
    }
    script = (
        "from nnunetv2.experiment_planning.plan_and_preprocess_entrypoints import preprocess_entry;"
        "preprocess_entry()"
    )
    dataset_id = DATASET.removeprefix("Dataset").split("_", 1)[0]
    subprocess.run([sys.executable, "-c", script, "-d", dataset_id, "-plans_name", ISOTROPIC,
                    "-c", "3d_fullres", "-np", "1", "--no_pbar"], env=environment, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--patch-zyx", type=int, nargs=3, default=(192, 128, 160))
    args = parser.parse_args()
    workspace = args.workspace.resolve(strict=True)
    target = prepare(workspace, args.patch_zyx)
    print(f"Prepared {target}", flush=True)
    preprocess(workspace)


if __name__ == "__main__":
    main()
