"""Train an isolated three-class baseline or a masked MRI reconstruction encoder."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import torch
from monai.data import CacheDataset, DataLoader, Dataset
from monai.losses import DiceCELoss
from monai.utils import set_determinism

from .data import PATCH, build_model, transforms
from .data_audit import MANIFEST, load_split

ENCODER = ("enc1.", "enc2.", "enc3.", "enc4.", "bottleneck.")


def initialize(model, path, task, digest):
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state.get("manifest_sha256") != digest or state.get("task") != 1:
        raise ValueError("Initialization requires a Task 1 checkpoint from this exact split")
    weights = state["model_state_dict"]
    if state["pretrain"]:
        current = model.state_dict()
        weights = {k: weights[k] if k.startswith(ENCODER) else v for k, v in current.items()}
    elif task != 2:
        raise ValueError("Supervised Task 1 initialization is for Task 2 transfer only")
    model.load_state_dict(weights)


def reconstruction_loss(model, image):
    # Mask contiguous 16-voxel cubes. Score only the hidden voxels.
    grid = [n // 16 for n in image.shape[2:]]
    noise = torch.rand(image.shape[0], 1, *grid, device=image.device)
    mask = torch.nn.functional.interpolate(noise, size=image.shape[2:]) < 0.5
    estimate = model(image.masked_fill(mask, 0))
    return ((estimate.float() - image).square() * mask).sum() / mask.sum().clamp_min(1)


def train(args):
    set_determinism(seed=42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = load_split(args.task, "pretrain" if args.pretrain else "train")
    digest = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    if not rows:
        raise ValueError("Empty training split")
    if args.smoke:
        rows = rows[:1]
    cache_rate = getattr(args, "cache_rate", 0)
    sw_batch_size = getattr(args, "sw_batch_size", 1)
    patch_size = tuple(getattr(args, "train_patch", PATCH))
    fine_tune = getattr(args, "fine_tune", None)

    def dataset(cases, transform):
        if cache_rate and not args.smoke:
            return CacheDataset(cases, transform, cache_rate=cache_rate, num_workers=1)
        return Dataset(cases, transform)

    loader = DataLoader(dataset(rows, transforms(True, args.pretrain, patch_size)), batch_size=1, shuffle=True)
    if not args.pretrain and not args.smoke:
        from .evaluate import validate
        val = DataLoader(dataset(load_split(args.task, "val"), transforms()), batch_size=1)

    model = build_model()
    if args.pretrain:
        model.output_conv = torch.nn.Conv3d(model.output_conv.in_channels, 1, 1)
    if args.init:
        initialize(model, args.init, args.task, digest)
    if fine_tune:
        checkpoint = torch.load(fine_tune, weights_only=True, map_location="cpu")
        if (checkpoint.get("manifest_sha256") != digest or checkpoint.get("task") != args.task
                or checkpoint.get("pretrain") is not False):
            raise ValueError("Fine-tuning requires a supervised checkpoint from this task and split")
        model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    learning_rate = 1e-4 if fine_tune else 3e-4
    encoder_lr = 1e-5 if args.init and args.task == 2 else learning_rate
    if getattr(args, "match_encoder_lr", False):
        encoder_lr = learning_rate
    if device.type == "cuda" and getattr(args, "thermal_guard", False):
        from .nnunet_pilot import cool_if_needed
    else:
        cool_if_needed = None
    optimizer = torch.optim.AdamW([
        {"params": [p for k, p in model.named_parameters() if k.startswith(ENCODER)],
         "lr": encoder_lr},
        {"params": [p for k, p in model.named_parameters() if not k.startswith(ENCODER)]},
    ], lr=learning_rate, weight_decay=1e-4)
    criterion = DiceCELoss(include_background=False, to_onehot_y=True, softmax=True)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    run = MANIFEST.parent / "runs" / uuid4().hex
    if not args.smoke:
        run.mkdir(parents=True)
        (run / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
        print(run, flush=True)
    best = -math.inf
    for epoch in range(1, args.epochs + 1):
        if cool_if_needed is not None:
            cool_if_needed()
        started = perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model.train()
        total = 0.
        for step, batch in enumerate(loader, start=1):
            image = batch["image"].as_tensor().to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                if args.pretrain:
                    loss = reconstruction_loss(model, image)
                else:
                    target = batch["label"].as_tensor().long().to(device)
                    loss = criterion(model(image), target)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(optimizer)
            scaler.update()
            total += loss.item()
            if args.smoke:
                if not torch.isfinite(norm) or norm.item() == 0:
                    raise FloatingPointError("Invalid gradient")
                memory = (f", peak reserved={torch.cuda.max_memory_reserved() / 2**20:.0f} MiB"
                          if device.type == "cuda" else "")
                print(f"{device}: patch {tuple(image.shape[2:])}, one training step, "
                      f"loss={total:.5f}, gradient norm={norm:.5f}{memory}")
                return
            if step % 25 == 0 or step == len(loader):
                print(f"Epoch {epoch}/{args.epochs}, patch {step}/{len(loader)}, "
                      f"mean loss {total / step:.4f}", flush=True)

        record = {"epoch": epoch, "loss": total / len(loader),
                  "train_seconds": round(perf_counter() - started, 2)}
        score = -record["loss"]
        if not args.pretrain:
            validation_started = perf_counter()
            record.update(validate(model, val, sw_batch_size))
            score = record["tumor_dice"]
            record["validation_seconds"] = round(perf_counter() - validation_started, 2)
        if device.type == "cuda":
            record["cuda_peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20)
        if not math.isfinite(score):
            raise FloatingPointError("Non-finite epoch score")
        print(record, flush=True)
        with (run / "history.jsonl").open("a") as file:
            print(json.dumps(record), file=file)
        if score > best:
            best = score
            torch.save(dict(record, model_state_dict=model.state_dict(), task=args.task,
                            manifest_sha256=digest, pretrain=args.pretrain,
                            train_patch=patch_size, sw_batch_size=sw_batch_size), run / "best.tmp")
            (run / "best.tmp").replace(run / "best.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=int, choices=[1, 2], required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--pretrain", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="One real patch update without saving")
    parser.add_argument("--init", type=Path)
    parser.add_argument("--match-encoder-lr", action="store_true",
                        help="Use the base learning rate for the encoder during Task 2 transfer")
    parser.add_argument("--thermal-guard", action="store_true",
                        help="Pause CUDA training between epochs when the GPU reaches 80 C")
    parser.add_argument("--fine-tune", type=Path, help="Start from a supervised checkpoint of the same task and split")
    parser.add_argument("--train-patch", nargs=3, type=int, default=PATCH, metavar=("X", "Y", "Z"),
                        help="Training patch dimensions, in voxels")
    parser.add_argument("--sw-batch-size", type=int, default=1, help="MRI patches per validation pass")
    parser.add_argument("--cache-rate", type=float, default=0,
                        help="Fraction of preprocessed scans held in RAM, from 0 to 1")
    options = parser.parse_args()
    if options.sw_batch_size < 1 or not 0 <= options.cache_rate <= 1:
        parser.error("Use a positive --sw-batch-size and --cache-rate between 0 and 1")
    if any(edge < 32 or edge % 16 for edge in options.train_patch):
        parser.error("Training patch dimensions must be multiples of 16 and at least 32")
    if options.fine_tune and (options.init or options.pretrain):
        parser.error("--fine-tune is for supervised training and cannot be combined with --init")
    if options.epochs < 1 or (options.pretrain and (options.task != 1 or options.init)):
        parser.error("Use positive epochs and pretrain only on Task 1 without --init")
    train(options)
