"""Check PANTHER volumes and freeze patient-separated splits. Never write to the dataset."""
import json
import math
import random
import re
from pathlib import Path

import numpy as np
import SimpleITK as sitk

DATA_ROOT = Path(__file__).resolve().parents[1] / "dataset"
MANIFEST = Path(__file__).resolve().parent / "local" / "manifest.json"


def patient(path):
    # The first filename field is the public case identifier, a proxy for patient.
    return Path(path).stem.split("_")[0]


def index(folder, pattern):
    found = {}
    for path in sorted(folder.glob("*.mha")):
        match = re.fullmatch(pattern, path.stem)
        if not match or match[1] in found:
            raise ValueError(f"Unexpected or duplicate case in {path}")
        found[match[1]] = path
    if not found:
        raise ValueError(f"No scans in {folder}")
    return found


def geometry(image):
    return np.array(image.GetSpacing() + image.GetOrigin() + image.GetDirection())


def check(image_path, label_path=None):
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(image_path))
    reader.ReadImageInformation()
    if (reader.GetDimension() != 3 or reader.GetNumberOfComponents() != 1
            or min(reader.GetSpacing()) <= 0 or not np.isfinite(geometry(reader)).all()):
        raise ValueError(f"Invalid MRI header in {image_path}")
    if label_path is None:
        return
    mask = sitk.ReadImage(str(label_path))
    if (mask.GetSize() != reader.GetSize() or mask.GetNumberOfComponentsPerPixel() != 1
            or not np.allclose(geometry(reader), geometry(mask), rtol=0, atol=1e-4)):
        raise ValueError(f"Image and mask grids differ for {label_path}")
    values = sitk.GetArrayViewFromImage(mask)
    counts = [np.count_nonzero(values == value) for value in (0, 1, 2)]
    if not all(counts) or sum(counts) != values.size:
        raise ValueError(f"Expected exactly background, tumor and pancreas in {label_path}")


def partition(rows, seed=42):
    ids = sorted({patient(row["image"]) for row in rows})
    if len(ids) < 2:
        raise ValueError("Need at least two patients")
    random.Random(seed).shuffle(ids)
    held = set(ids[:math.ceil(0.2 * len(ids))])
    groups = {"train": [], "val": []}
    for row in rows:
        groups["val" if patient(row["image"]) in held else "train"].append(row)
    return groups


def audit(root=DATA_ROOT):
    root = Path(root).resolve()
    result = {"root": str(root), "seed": 42}
    known = set()
    held = set()
    for task, case_pattern in [(1, r"(\d+_0001)"), (2, r"(\d+)")]:
        folder = root / f"Task{task}"
        images = index(folder / "ImagesTr", case_pattern + "_0000")
        masks = index(folder / "LabelsTr", case_pattern)
        if images.keys() != masks.keys():
            raise ValueError(f"Unpaired Task {task} cases: {images.keys() ^ masks.keys()}")
        ids = {patient(path) for path in images.values()}
        if ids & known:
            raise ValueError("Cross-task case overlap requires a shared patient split")
        known.update(ids)
        rows = []
        for key, image in images.items():
            check(image, masks[key])
            rows.append({"image": image.relative_to(root).as_posix(),
                         "label": masks[key].relative_to(root).as_posix()})
        groups = partition(rows, result["seed"])
        result[str(task)] = groups
        held.update(patient(row["image"]) for row in groups["val"])
    scans = index(root / "Task1" / "ImagesTr_unlabeled", r"(\d+_\d+)_0000")
    result["1"]["pretrain"] = []
    for scan in scans.values():
        check(scan)
        if patient(scan) not in held:
            result["1"]["pretrain"].append({"image": scan.relative_to(root).as_posix()})
    result["excluded"] = len(scans) - len(result["1"]["pretrain"])
    return result


def load_split(task, split, root=DATA_ROOT, manifest=MANIFEST):
    root = Path(root).resolve()
    if not manifest.exists():
        raise FileNotFoundError("Run python -m v2.data_audit before training")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if root != Path(data["root"]):
        raise ValueError("Dataset root changed. Audit the dataset again.")
    rows = data[str(task)][split]
    if split != "val":
        held = {patient(row["image"]) for key in ("1", "2") for row in data[key]["val"]}
        if any(patient(row["image"]) in held for row in rows):
            raise ValueError("Validation case in training split")
    return [{k: str(root / v) for k, v in row.items()} for row in rows]


if __name__ == "__main__":
    data = audit()
    MANIFEST.parent.mkdir(exist_ok=True)
    temporary = MANIFEST.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(MANIFEST)
    for task in ("1", "2"):
        print(f"Task {task}", {key: len(rows) for key, rows in data[task].items()})
    print("Excluded unlabeled scans from held-out cases:", data["excluded"])
