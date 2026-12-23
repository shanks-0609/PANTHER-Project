"""Export a binary PANTHER Task 1 tumor mask from a frozen fold triplet."""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import SimpleITK as sitk

from v2.score_additive_tumor_rescue import experiment
from v2.validate_resenc_external import load_predictor, predict


def fold_runs(local, fold):
    return [experiment(local / f"nnunet-{prefix}fold{fold}", fold)
            for prefix in ("", "crop", "resenc-")]


def export(image_path, output, runs, arm):
    if image_path.resolve() == output.resolve() or output.exists():
        raise FileExistsError(f"Choose a new output path: {output}")
    extension = ".nii.gz" if output.name.endswith(".nii.gz") else output.suffix
    if extension not in (".mha", ".nii", ".nii.gz"):
        raise ValueError("Choose an .mha, .nii, or .nii.gz output")
    image = sitk.ReadImage(str(image_path))
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("Expected one scalar three-dimensional MRI")

    os.environ["nnUNet_compile"] = "false"
    import torch

    torch.set_num_threads(2)
    models = [load_predictor(run) for run in runs]
    _, masks = predict(models, image)
    mask = sitk.GetImageFromArray(masks[arm].astype("uint8"))
    mask.CopyInformation(image)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        temporary = Path(scratch) / f"mask{extension}"
        sitk.WriteImage(mask, str(temporary), True)
        if not sitk.ReadImage(str(temporary)).IsSameImageGeometryAs(image):
            raise ValueError("Exported mask geometry differs from the MRI")
        os.link(temporary, output)
    print(f"Saved {arm} tumor mask to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    checkpoints = parser.add_mutually_exclusive_group(required=True)
    checkpoints.add_argument("--fold", type=int, choices=range(5),
                             help="Pick a frozen triplet from v2/local.")
    checkpoints.add_argument("--runs", nargs=3, type=Path, metavar=("FULL", "CROP", "RESENC"),
                             help="Epoch-50 experiment directories containing best.json.")
    parser.add_argument("--local", type=Path, default=Path("v2/local"))
    parser.add_argument("--arm", choices=("fallback", "gated"), default="fallback")
    args = parser.parse_args()
    export(args.image, args.output, args.runs or fold_runs(args.local, args.fold), args.arm)
