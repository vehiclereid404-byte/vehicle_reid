"""Checks of the sampled-detection integration check (src/tracking/check_sampled_detections.py)."""
import unittest

import numpy as np
import pandas as pd

from src.tracking.check_sampled_detections import iou_matrix, pairs, parse


class SampledDetectionsTest(unittest.TestCase):
    def test_iou(self):
        a = np.array([[0, 0, 10, 10.0]])
        b = np.array([[0, 0, 10, 10.0], [5, 0, 15, 10.0], [20, 20, 30, 30.0]])
        np.testing.assert_allclose(iou_matrix(a, b)[0], [1.0, 50 / 150, 0.0])

    def test_pairs_are_one_to_one(self):
        a = np.array([[0, 0, 10, 10.0], [1, 0, 11, 10.0]])
        b = np.array([[0, 0, 10, 10.0]])
        self.assertEqual(len(pairs(a, b)), 1)                       # one track box, so at most one pair
        self.assertEqual(len(pairs(a, np.empty((0, 4)))), 0)
        self.assertEqual(len(pairs(np.array([[0, 0, 10, 10.0]]), np.array([[6, 0, 16, 10.0]]))), 0)   # IoU < 0.5

    def test_parse_image_name(self):
        d = parse(pd.DataFrame({"image": ["cam01_000001.jpg", "cam04_001341.jpg", "bad.jpg"]}))
        self.assertEqual(d.cam.tolist()[:2], ["cam01", "cam04"])
        self.assertEqual(d.frame.tolist()[:2], [1, 1341])
        self.assertTrue(d.cam.isna().iloc[2])


if __name__ == "__main__":
    unittest.main()
