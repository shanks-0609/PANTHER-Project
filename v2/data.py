"""Shared MRI geometry, sampling and inference for the three-class model."""
import torch
from monai import transforms as T
from monai.inferers import sliding_window_inference
from v2.model import AttentionUNet3D

PATCH = (96, 96, 48)
SPACING = (1., 1., 1.5)
TUMOR = 1
PANCREAS = 2


def build_model():
    return AttentionUNet3D(in_channels=1, out_channels=3,
                           features=(32, 64, 128, 256, 512), dropout=0.2)


def transforms(train=False, pretrain=False, patch_size=PATCH):
    keys = ("image", "label")
    ops = [
        T.LoadImaged(keys, reader="ITKReader", ensure_channel_first=True, allow_missing_keys=True),
        T.Orientationd(keys, axcodes="RAS", labels=None, allow_missing_keys=True),
        T.Spacingd(keys, SPACING, mode=("bilinear", "nearest"), allow_missing_keys=True),
        T.NormalizeIntensityd("image", nonzero=True),
    ]
    if train:
        if pretrain:
            ops.extend([
                T.SpatialPadd("image", patch_size),
                T.RandSpatialCropd("image", patch_size, random_size=False),
            ])
        else:
            ops.extend([
                T.SpatialPadd(keys, patch_size),
                # Half the centers target tumor. Sample pancreas explicitly as a hard negative.
                T.RandCropByLabelClassesd(keys, "label", patch_size, ratios=(1, 2, 1),
                                          num_classes=3, num_samples=1,
                                          max_samples_per_class=100000),
                T.RandFlipd(keys, prob=0.5, spatial_axis=0),
                T.RandScaleIntensityd("image", factors=0.1, prob=0.5),
            ])
    return T.Compose(ops)


@torch.inference_mode()
def predict(model, images, sw_batch_size=1):
    """Stitch patches on CPU to avoid allocating the whole volume on GPU."""
    device = next(model.parameters()).device
    model.eval()
    with torch.autocast(device.type, enabled=device.type == "cuda"):
        return sliding_window_inference(
            images.cpu(), PATCH, sw_batch_size, model, overlap=0.5, mode="gaussian",
            sw_device=device, device="cpu",
        )
