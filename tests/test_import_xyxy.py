"""Checks of the x1,y1,x2,y2 -> contract importer (src/tracking/import_xyxy.py)."""
import unittest

import numpy as np
import pandas as pd

from src.tracking.import_xyxy import check_source, convert


def _src(**over):
    d = pd.DataFrame({"frame": [1, 1, 2], "track_id": [5, 7, 5], "x1": [10.5, 3800.0, 12.0],
                      "y1": [20.0, 30.0, 21.0], "x2": [110.5, 3900.0, 112.0], "y2": [80.0, 90.0, 81.0]})
    return d.assign(**over)


class ImportTest(unittest.TestCase):
    def test_convert_keeps_rows_ids_and_box(self):
        s = _src()
        t = convert(s)
        self.assertEqual(list(t.columns), ["frame", "track_id", "x", "y", "w", "h", "score", "cls"])
        self.assertEqual(t.frame.tolist(), s.frame.tolist())
        self.assertEqual(t.track_id.tolist(), s.track_id.tolist())
        np.testing.assert_allclose(t.x + t.w, s.x2)
        np.testing.assert_allclose(t.y + t.h, s.y2)
        self.assertTrue(t.score.isna().all())          # unknown, never a made-up confidence
        self.assertTrue((t.cls == 2).all())

    def test_clean_source_and_outside_image_is_only_counted(self):
        errors, s = check_source(_src(), 1, 1350)
        self.assertEqual(errors, [])
        self.assertEqual((s["rows"], s["tracks"], s["rows_box_outside_image"]), (3, 2, 1))   # x2 = 3900 > 3840

    def test_errors(self):
        dup = pd.concat([_src(), _src().iloc[[0]]], ignore_index=True)
        self.assertTrue(any("duplicate" in e for e in check_source(dup, 1, 1350)[0]))
        self.assertTrue(any("w <= 0" in e for e in check_source(_src(x2=[10.5, 3900.0, 112.0]), 1, 1350)[0]))
        self.assertTrue(any("non-finite" in e for e in check_source(_src(y1=[np.nan, 30.0, 21.0]), 1, 1350)[0]))
        self.assertTrue(any("columns" in e for e in check_source(_src().drop(columns="y2"), 1, 1350)[0]))

    def test_frames_outside_window_counted(self):
        _, s = check_source(_src(frame=[1, 1, 2000]), 1, 1350)
        self.assertEqual(s["rows_outside_window"], 1)


if __name__ == "__main__":
    unittest.main()
