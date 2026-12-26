import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk

from v2 import data_audit as audit


class AuditTests(unittest.TestCase):
    def test_split_groups_sequences_and_is_order_independent(self):
        rows = [{"image": f"{i}_{j}_0000.mha"} for i in range(6) for j in range(3)]
        result = audit.partition(rows)
        self.assertEqual(len(result["val"]), 6)
        self.assertEqual(result["val"], audit.partition(rows[::-1])["val"][::-1])
        self.assertFalse({audit.patient(r["image"]) for r in result["train"]}
                         & {audit.patient(r["image"]) for r in result["val"]})

    def test_mask_grid_and_classes(self):
        with tempfile.TemporaryDirectory() as tmp:
            image, label = (Path(tmp) / name for name in ("scan.mha", "mask.mha"))
            data = np.arange(27, dtype=np.uint8).reshape(3, 3, 3) % 3
            mask = sitk.GetImageFromArray(data)
            sitk.WriteImage(mask, str(image))
            sitk.WriteImage(mask, str(label))
            audit.check(image, label)
            mask.SetOrigin((0., 0., 1.))
            sitk.WriteImage(mask, str(label))
            with self.assertRaisesRegex(ValueError, "grids"):
                audit.check(image, label)
            sitk.WriteImage(sitk.GetImageFromArray(data % 2), str(label))
            with self.assertRaisesRegex(ValueError, "tumor"):
                audit.check(image, label)

    @patch.object(audit, "check")
    def test_pretrain_excludes_all_held_sequences(self, _):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for task in (1, 2):
                for i in range(5):
                    case = f"{task}{i}"
                    key = case + ("_0001" if task == 1 else "")
                    folder = root / f"Task{task}"
                    for path in [folder / "ImagesTr" / f"{key}_0000.mha",
                                 folder / "LabelsTr" / f"{key}.mha",
                                 root / "Task1/ImagesTr_unlabeled" / f"{case}_0002_0000.mha"]:
                        path.parent.mkdir(exist_ok=True, parents=True)
                        path.touch()
            result = audit.audit(root)
            self.assertEqual(result["excluded"], 2)
            seen = {audit.patient(r["image"]) for r in result["1"]["pretrain"]}
            for task in ("1", "2"):
                self.assertNotIn(audit.patient(result[task]["val"][0]["image"]), seen)
