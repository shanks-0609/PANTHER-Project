import unittest

import numpy as np
import SimpleITK as sitk

from v2.evaluate import restore_mask
from v2.metrics import summarize, tumor_metrics


class EvaluationTests(unittest.TestCase):
    def test_tumor_only_and_empty_distance_handling(self):
        truth = np.array([[[2, 1, 0]]])
        pred = np.array([[[1, 2, 0]]])
        row = tumor_metrics(pred, truth, (2, 1, 1))
        self.assertEqual(row["dice"], 0)
        empty = tumor_metrics(np.zeros_like(truth), truth, (2, 1, 1))
        self.assertIsNone(empty["masd_mm"])
        self.assertEqual(empty["volume_error_ml"], -0.002)
        self.assertEqual(summarize([empty, row])["finite_distance_cases"], 1)

    def test_spacing_and_inclusive_tolerance(self):
        a = np.array([[[1]], [[0]]])
        b = a[::-1]
        self.assertEqual(tumor_metrics(a, b, (5, 1, 1))["surface_dice_5mm"], 1)
        result = tumor_metrics(a, b, (6, 1, 1))
        self.assertEqual(result["surface_dice_5mm"], 0)
        self.assertEqual(result["hd95_mm"], 6)
        self.assertEqual(result["masd_mm"], 6)

    def test_native_geometry(self):
        reference = sitk.Image([3, 4, 5], sitk.sitkFloat32)
        reference.SetOrigin((10, 20, 30))
        reference.SetSpacing((2, 3, 4))
        affine = np.diag([1., 3., 4., 1.])
        affine[:3, 3] = [-14, -29, 30]
        values = np.zeros((5, 4, 5), dtype=np.uint8)
        values[2, 0, 4] = 1
        mask = restore_mask(values, affine, reference)
        self.assertEqual(mask[1, 3, 4], 1)
        self.assertEqual(mask.GetSize(), reference.GetSize())
        self.assertEqual(mask.GetOrigin(), reference.GetOrigin())
        self.assertEqual(mask.GetSpacing(), reference.GetSpacing())
        self.assertEqual(mask.GetDirection(), reference.GetDirection())
