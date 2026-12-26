"""End-to-end regression on artificial volumes. No real data or persistent runs."""
import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk
import torch

from v2 import train, evaluate
from v2.model import AttentionUNet3D


class PipelineTest(unittest.TestCase):
    def test_train_reload_and_export(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            manifest.write_text("{}")
            rows = {}
            for i, split in enumerate(("train", "val")):
                labels = np.zeros((48, 96, 96), dtype=np.uint8)
                labels[8:32, 32:64, 32:64] = 2
                labels[12:20, 40:50, 40:50] = 1
                noise = np.random.default_rng(i).normal(size=labels.shape)
                row = {}
                for key, values in (("image", (noise + labels).astype("float32")), ("label", labels)):
                    volume = sitk.GetImageFromArray(values)
                    volume.SetSpacing((1, 1, 1.5))
                    volume.SetOrigin((4, 5, 6))
                    row[key] = str(root / f"{split}_{key}.mha")
                    sitk.WriteImage(volume, row[key])
                rows[split] = [row]

            def small_model():
                return AttentionUNet3D(features=(4, 8, 16, 32, 64))

            def split_rows(task, split):
                return rows[split]

            with (patch.object(train, "MANIFEST", manifest),
                  patch.object(evaluate, "MANIFEST", manifest),
                  patch.object(train, "load_split", split_rows),
                  patch.object(evaluate, "load_split", split_rows),
                  patch.object(train, "build_model", small_model),
                  patch("v2.data.build_model", small_model)):
                train.train(argparse.Namespace(task=1, init=None, smoke=False, epochs=1, pretrain=False))
                checkpoint = next(root.glob("runs/*/best.pt"))
                evaluate.evaluate(checkpoint, export=True)
                out = next(root.glob("evaluation-*"))
                score = json.loads((out / "results.json").read_text())["summary"]["dice"]
                self.assertAlmostEqual(score, torch.load(checkpoint, map_location="cpu", weights_only=True)["tumor_dice"])
                mask = sitk.ReadImage(str(out / "val_label.mha"))
                self.assertEqual(mask.GetOrigin(), (4, 5, 6))
                self.assertEqual(mask.GetSpacing(), (1, 1, 1.5))
                self.assertLessEqual(sitk.GetArrayFromImage(mask).max(), 1)
