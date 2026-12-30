"""Prepare a training-only nnU-Net dataset from the audited PANTHER Task 1 split."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

from v2.data_audit import MANIFEST, load_split

DATASET = "Dataset771_PantherTask1"


def prepare(workspace, manifest=MANIFEST):
    training, held_out = (load_split(1, split, manifest=manifest) for split in ("train", "val"))
    if not training or not held_out:
        raise ValueError("Both training and validation scans are required")
    root = workspace / "raw" / DATASET
    root.mkdir(parents=True, exist_ok=False)
    for name in ("imagesTr", "labelsTr"):
        (root / name).mkdir()
    for row in training:
        image, label = Path(row["image"]), Path(row["label"])
        if image.stem != f"{label.stem}_0000":
            raise ValueError(f"Mismatched image and label for {label.stem}")
        shutil.copyfile(image, root / "imagesTr" / image.name)
        shutil.copyfile(label, root / "labelsTr" / label.name)
    spec = {
        "channel_names": {"0": "MRI"},
        "labels": {"background": 0, "tumor": 1, "pancreas": 2},
        "numTraining": len(training),
        "file_ending": ".mha",
        "overwrite_image_reader_writer": "SimpleITKIO",
    }
    (root / "dataset.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    provenance = {
        "split_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "training_count": len(training),
        "held_out_count": len(held_out),
    }
    (workspace / "split.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"Prepared {len(training)} training cases. Kept {len(held_out)} scans out of nnU-Net planning.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--split-manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    prepare(args.workspace.resolve(), args.split_manifest.resolve())
