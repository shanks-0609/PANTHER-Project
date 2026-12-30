"""Check that the network can learn a fixed training patch before a long run."""
import json

import torch
from monai.losses import DiceCELoss
from monai.utils import set_determinism

from .data import build_model, transforms
from .data_audit import load_split
from .evaluate import native_prediction
import SimpleITK as sitk


def run():
    set_determinism(seed=42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    row = load_split(1, "train")[0]
    crop = transforms(train=True)
    for _ in range(20):
        sample = crop(row)[0]
        y = sample["label"].as_tensor().long()[None]
        if (y == 1).sum() >= 500 and (y == 2).any():
            break
    else:
        raise RuntimeError("Could not sample both structures")
    x = sample["image"].as_tensor()[None].to(device)
    y = y.to(device)
    model = build_model().to(device)
    for layer in model.modules():
        if isinstance(layer, (torch.nn.Dropout, torch.nn.Dropout3d)):
            layer.eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    criterion = DiceCELoss(include_background=False, to_onehot_y=True, softmax=True)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda", init_scale=256)
    truth = y == 1
    for step in range(101):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(x)
            loss = criterion(logits, y)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite loss")
        if step % 10 == 0:
            pred = logits.argmax(1, keepdim=True) == 1
            score = (2 * (pred & truth).sum() / (pred.sum() + truth.sum())).item()
            print(json.dumps(dict(step=step, loss=loss.item(), patch_dice=score)), flush=True)
            if step == 0:
                initial = loss.item()
            if step == 100:
                break
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    if score < 0.5 or loss.item() >= initial:
        raise RuntimeError("Patch learning check failed")
    from monai.data import DataLoader, Dataset
    batch = next(iter(DataLoader(Dataset([{"image": row["image"]}], transforms()), batch_size=1)))
    mask = native_prediction(model, batch["image"])
    count = int((sitk.GetArrayViewFromImage(mask) == 1).sum())
    print("Training volume predicted tumor voxels:", count)
    if not count:
        raise RuntimeError("Empty full-volume prediction")


if __name__ == "__main__":
    run()
