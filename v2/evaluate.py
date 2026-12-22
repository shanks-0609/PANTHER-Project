"""Evaluate a v2 checkpoint on its own validation split, in native scan space."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import numpy as np
import SimpleITK as sitk
import torch

from v2.data_audit import MANIFEST, load_split
from v2.metrics import dice, summarize, tumor_metrics


def restore_mask(classes_xyz, affine_ras, reference):
    """Convert MONAI's RAS voxel transform to ITK LPS before resampling."""
    affine = np.diag([-1., -1., 1., 1.]) @ np.asarray(affine_ras)
    axes = affine[:3, :3]
    spacing = np.linalg.norm(axes, axis=0)
    mask = sitk.GetImageFromArray(classes_xyz.transpose(2, 1, 0).astype(np.uint8))
    mask.SetOrigin(affine[:3, 3].tolist())
    mask.SetSpacing(spacing.tolist())
    mask.SetDirection((axes / spacing).ravel().tolist())
    return sitk.Resample(mask, reference, sitk.Transform(), sitk.sitkNearestNeighbor, 0)


def native_prediction(model, images, sw_batch_size=1):
    from v2.data import predict

    if len(images) != 1:
        raise ValueError("Use one validation scan per batch")
    reference = sitk.ReadImage(str(images.meta["filename_or_obj"][0]))
    logits = predict(model, images.as_tensor(), sw_batch_size)
    classes = logits[0].argmax(dim=0).byte().numpy()
    return restore_mask(classes, images.affine[0].cpu().numpy(), reference)


@torch.inference_mode()
def validate(model, val_loader, sw_batch_size=1):
    """Use the same native-grid predictions as the standalone evaluator."""
    scores = []
    empty = 0
    for batch in val_loader:
        mask = native_prediction(model, batch["image"], sw_batch_size)
        label = sitk.ReadImage(str(batch["label"].meta["filename_or_obj"][0]))
        predicted_tumor = sitk.GetArrayViewFromImage(mask) == 1
        empty += int(not predicted_tumor.any())
        scores.append(dice(predicted_tumor, sitk.GetArrayViewFromImage(label) == 1))
    return {
        "tumor_dice": sum(scores) / len(scores),
        "validation_cases": len(scores),
        "empty_predictions": empty,
        "zero_overlap_cases": scores.count(0.0),
    }


def evaluate(checkpoint, export=False, sw_batch_size=1):
    from monai.data import DataLoader, Dataset
    from v2.data import build_model, transforms

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state.get("pretrain"):
        raise ValueError("Reconstruction checkpoints cannot be evaluated as segmenters")
    digest = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    if state.get("manifest_sha256") != digest:
        raise ValueError("Checkpoint does not match the audited split")
    task = state["task"]
    cases = load_split(task, "val")
    model = build_model()
    model.load_state_dict(state["model_state_dict"])
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    with checkpoint.open("rb") as f:
        model_hash = hashlib.file_digest(f, "sha256").hexdigest()
    out = Path(mkdtemp(prefix="evaluation-", dir=MANIFEST.parent))
    rows = []
    images = [{"image": c["image"]} for c in cases]
    loader = DataLoader(Dataset(images, transforms(train=False)), batch_size=1)
    for index, (case, batch) in enumerate(zip(cases, loader, strict=True), start=1):
        key = Path(case["label"]).stem
        started = perf_counter()
        pred = native_prediction(model, batch["image"], sw_batch_size)
        prediction_seconds = round(perf_counter() - started, 2)
        label = sitk.ReadImage(case["label"])
        scores = tumor_metrics(sitk.GetArrayViewFromImage(pred),
                               sitk.GetArrayViewFromImage(label), label.GetSpacing()[::-1])
        rows.append(dict(case=key, prediction_seconds=prediction_seconds, **scores))
        if export:
            sitk.WriteImage(pred == 1, str(out / f"{key}.mha"), True)
        print(f"Evaluated scan {index}/{len(cases)} in {prediction_seconds:.2f}s", flush=True)
    report = dict(task=task, split="val", epoch=state["epoch"], manifest_sha256=digest,
                  sw_batch_size=sw_batch_size,
                  checkpoint_sha256=model_hash, summary=summarize(rows), cases=rows)
    (out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(out, report["summary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--export", action="store_true", help="Write native-grid binary tumor masks")
    parser.add_argument("--sw-batch-size", type=int, default=1, help="MRI patches per inference pass")
    args = parser.parse_args()
    if args.sw_batch_size < 1:
        parser.error("--sw-batch-size must be positive")
    evaluate(args.checkpoint, args.export, args.sw_batch_size)
