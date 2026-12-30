"""Train a fixed-budget pancreas-only localizer on whole MR-Linac volumes."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
import SimpleITK as sitk
import torch
from monai.losses import DiceCELoss
from monai.networks.nets import UNet
from monai.utils import set_determinism
from torch.utils.data import DataLoader, TensorDataset

from v2.data_audit import MANIFEST, load_split
from v2.metrics import dice
from v2.nnunet_crop_fold import pancreas_roi
from v2.nnunet_pilot import cool_if_needed

SIZE = (96, 96, 64)


def read_case(row):
    image = sitk.ReadImage(row["image"])
    label = sitk.ReadImage(row["label"])
    if not image.IsSameImageGeometryAs(label):
        raise ValueError("Image and label must be aligned")
    return sitk.DICOMOrient(image, "LPS"), sitk.DICOMOrient(label, "LPS")


def coarse_volume(image):
    step = np.asarray(image.GetSpacing())
    spacing = step * np.asarray(image.GetSize()) / SIZE
    direction = np.asarray(image.GetDirection()).reshape(3, 3)
    origin = np.asarray(image.GetOrigin()) + direction @ ((spacing - step) / 2)
    return sitk.Resample(image, SIZE, sitk.Transform(), sitk.sitkLinear, origin.tolist(),
                         spacing.tolist(), image.GetDirection(), 0, sitk.sitkFloat32)


def image_tensor(coarse):
    values = sitk.GetArrayFromImage(coarse)
    foreground = values != 0
    voxels = values[foreground]
    if not voxels.size:
        raise ValueError("Empty image")
    values[foreground] = (voxels - voxels.mean()) / max(float(voxels.std()), 1e-6)
    return torch.from_numpy(values[None])


def training_data(rows):
    samples = []
    masks = []
    for index, row in enumerate(rows, 1):
        image, label = read_case(row)
        coarse = coarse_volume(image)
        samples.append(image_tensor(coarse))
        target = sitk.Resample(label, coarse, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        mask = sitk.GetArrayFromImage(target) == 2
        if not mask.any():
            raise ValueError("No pancreas on training grid")
        masks.append(torch.from_numpy(mask[None].astype(np.int64)))
        if index % 10 == 0:
            print(f"Prepared {index}/{len(rows)} training scans", flush=True)
    return TensorDataset(torch.stack(samples), torch.stack(masks))


@torch.inference_mode()
def evaluate(model, rows):
    model.eval()
    results = []
    for row in rows:
        image, label = read_case(row)
        coarse = coarse_volume(image)
        logits = model(image_tensor(coarse)[None].cuda())
        raw = logits.argmax(1)[0].byte().cpu().numpy() * 2
        predicted = sitk.GetImageFromArray(raw)
        predicted.CopyInformation(coarse)
        predicted = sitk.Resample(predicted, image, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
        truth = sitk.GetArrayViewFromImage(label)
        target = truth == 1
        if not target.any():
            raise ValueError("Missing tumor on the development grid")
        roi = pancreas_roi(predicted)
        coverage = None
        fraction = None
        if roi:
            size, offset = roi
            box = tuple(slice(a, a + n) for a, n in zip(offset[::-1], size[::-1], strict=True))
            coverage = np.count_nonzero(target[box]) / np.count_nonzero(target)
            fraction = float(np.prod(size) / target.size)
        results.append({"case": Path(row["label"]).stem, "target_coverage": coverage,
                        "crop_fraction": fraction,
                        "pancreas_dice": dice(sitk.GetArrayViewFromImage(predicted) == 2, truth == 2)})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=MANIFEST.parent / "task2-localizer")
    parser.add_argument("--epochs", type=int, default=30, help="Number of additional training epochs")
    parser.add_argument("--resume-weights", type=Path)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    set_determinism(seed=42)
    torch.set_num_threads(2)
    manifest_hash = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    train = load_split(2, "train")
    val = load_split(2, "val")
    if (len(train), len(val)) != (40, 10):
        raise ValueError("Expected the previously audited 40/10 split")
    args.out.mkdir()
    loader = DataLoader(training_data(train), batch_size=2, shuffle=True)
    model = UNet(spatial_dims=3, in_channels=1, out_channels=2, channels=(8, 16, 32, 64),
                 strides=(2, 2, 2), num_res_units=1)
    completed = 0
    if args.resume_weights:
        checkpoint = torch.load(args.resume_weights, map_location="cpu", weights_only=True)
        if checkpoint["manifest_sha256"] != manifest_hash or checkpoint["size_xyz"] != SIZE:
            raise ValueError("Localizer checkpoint does not match this dataset and grid")
        model.load_state_dict(checkpoint["weights"])
        completed = checkpoint["epoch"]
    model.cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    loss_fn = DiceCELoss(include_background=False, to_onehot_y=True, softmax=True)
    scaler = torch.amp.GradScaler("cuda")
    final_epoch = completed + args.epochs
    for epoch in range(completed + 1, final_epoch + 1):
        cool_if_needed()
        model.train()
        losses = []
        for images, target in loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                loss = loss_fn(model(images.cuda()), target.cuda())
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite pancreas loss")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.item())
        print(f"Epoch {epoch}/{final_epoch}: loss {mean(losses):.5f}", flush=True)
    torch.save({"epoch": final_epoch, "size_xyz": SIZE, "weights": model.state_dict(),
                "manifest_sha256": manifest_hash}, args.out / "checkpoint.pt")
    results = evaluate(model, val)
    (args.out / "cases.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    found = [row for row in results if row["target_coverage"] is not None]
    retained = sum(row["target_coverage"] >= .95 for row in found)
    minimum = min((row["target_coverage"] for row in found), default=0)
    crop_fraction = mean(row["crop_fraction"] for row in found) if found else 0
    screen = len(found) == len(val) and retained >= 9 and minimum >= .80
    protocol = (f"This continuation started from epoch {completed} weights and restarted AdamW. "
                f"It trained for {args.epochs} additional epochs on the same 40 Task 2 scans." if completed
                else f"This pancreas-only pilot trained for {args.epochs} epochs on the 40 Task 2 training scans.")
    summary = [
        "# Task 2 whole-volume pancreas localizer", "",
        protocol,
        "The largest predicted pancreas component and a 20 mm margin defined the crop. "
        f"The epoch-{final_epoch} checkpoint was evaluated on the 10 development scans.", "",
        f"- Mean pancreas Dice was {mean(row['pancreas_dice'] for row in results):.5f}.",
        f"- A crop was found in {len(found)}/10 scans. The crop retained at least 95% of tumor voxels in {retained}/10 scans.",
        f"- Minimum target retention among found crops was {minimum:.1%}. Crops covered {crop_fraction:.1%} of the scan grid on average.",
        f"- The feasibility screen {'passed' if screen else 'failed'}. It requires a crop for all 10 scans, "
        "at least 95% target retention on nine or more scans, and at least 80% on every scan.", "",
        "This experiment measured localization and crop coverage. Tumor segmentation and independent validation remain pending.", "",
    ]
    (args.out / "results.md").write_text("\n".join(summary), encoding="utf-8")


if __name__ == "__main__":
    main()
