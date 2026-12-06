"""Small checks of track aggregation and the val-window subset crop index (no model, no images)."""
import unittest

import numpy as np
import pandas as pd

from src.reid.embed_tracks import track_means
from src.reid.subset_track_crops import build_index


class TrackMeansTest(unittest.TestCase):
    def test_mean_per_track_is_unit_length_and_sorted(self):
        emb = np.array([[1, 0], [0, 1], [1, 0], [0, -1]], dtype=np.float32)
        ids, mean = track_means(np.array([7, 7, 3, 3]), emb)
        np.testing.assert_array_equal(ids, [3, 7])
        np.testing.assert_allclose(mean, [[np.sqrt(.5), -np.sqrt(.5)], [np.sqrt(.5), np.sqrt(.5)]], atol=1e-6)
        self.assertEqual(mean.dtype, np.float32)

    def test_single_crop_track_keeps_its_embedding(self):
        ids, mean = track_means(np.array([5]), np.array([[0.6, 0.8]], dtype=np.float32))
        np.testing.assert_allclose(mean, [[0.6, 0.8]], atol=1e-6)

    def test_opposite_crops_are_rejected(self):
        with self.assertRaises(ValueError):
            track_means(np.array([1, 1]), np.array([[1, 0], [-1, 0]], dtype=np.float32))


def _tracks():
    rows = [(f, 1, 100.0 + f, 50.0, 80.0, 60.0) for f in range(1, 21)]      # track 1 frames 1..20, has crops
    rows += [(f, 2, 300.0, 50.0, 30.0, 20.0) for f in range(5, 9)]          # track 2 frames 5..8, no crops
    return pd.DataFrame(rows, columns=["frame", "track_id", "x", "y", "w", "h"]).assign(score=1.0, cls=2)


class SubsetIndexTest(unittest.TestCase):
    def test_index_schema_selection_and_skips(self):
        crops = pd.DataFrame({"path": [f"img_{f}.jpg" for f in range(2, 21, 2)], "cam": "cam01",
                              "frame": list(range(2, 21, 2)), "track_id": 1, "w": 80, "h": 60})
        index, skipped = build_index(crops, {"cam01": _tracks()}, 1, 20)
        self.assertEqual(list(index.columns), ["tracks", "cam", "track_id", "frame", "w", "h", "path"])
        self.assertTrue((index.track_id == 1).all())
        self.assertLessEqual(len(index), 8)                                  # K = 8 of the 10 crops
        self.assertTrue(index.frame.isin(crops.frame).all())
        self.assertEqual(skipped.track_id.tolist(), [2])
        self.assertFalse(bool(skipped.at_window_edge.iloc[0]))

    def test_crop_outside_window_is_ignored(self):
        crops = pd.DataFrame({"path": ["a.jpg", "b.jpg"], "cam": "cam01", "frame": [3, 30],
                              "track_id": 1, "w": 80, "h": 60})
        index, _ = build_index(crops, {"cam01": _tracks()}, 1, 20)
        self.assertEqual(index.frame.tolist(), [3])

    def test_crop_on_wrong_track_is_rejected(self):
        crops = pd.DataFrame({"path": ["a.jpg"], "cam": "cam01", "frame": [15], "track_id": 2, "w": 30, "h": 20})
        with self.assertRaises(ValueError):
            build_index(crops, {"cam01": _tracks()}, 1, 20)

    def test_crop_size_mismatch_is_rejected(self):
        crops = pd.DataFrame({"path": ["a.jpg"], "cam": "cam01", "frame": [4], "track_id": 1, "w": 40, "h": 60})
        with self.assertRaises(ValueError):
            build_index(crops, {"cam01": _tracks()}, 1, 20)


if __name__ == "__main__":
    unittest.main()
