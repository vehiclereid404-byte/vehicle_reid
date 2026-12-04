"""Runs the tracker in settings.py on every frame of a split, for each camera, for example
    python tracking/track.py val
Saves runs/<run>/<split>/<cam>.csv: frame, track_id, x1, y1, x2, y2."""
import importlib
import sys

import numpy as np
import pandas as pd
from settings import BOXES, CAMS, DATASET, ROOT, RUN, SPLITS, TRACKER


def load_boxes(cam, split):
    """The boxes to track: frame, x1, y1, x2, y2, score."""
    if BOXES == "labels":                       # the perfect boxes: the answer key without its IDs
        t = pd.read_csv(DATASET / "tracking" / f"{cam}.csv")
        return pd.DataFrame({"frame": t.frame, "x1": t.x, "y1": t.y, "x2": t.x + t.w, "y2": t.y + t.h, "score": 1.0})
    return pd.read_csv(ROOT / "runs" / BOXES / "every_frame" / split / f"{cam}.csv")   # a detection run's boxes


def main():
    tracker_code = importlib.import_module(f"trackers.{TRACKER}")
    for split in sys.argv[1:] or ["val"]:
        first, last = SPLITS.loc[split]
        (RUN / split).mkdir(parents=True, exist_ok=True)
        for cam in CAMS:
            boxes = load_boxes(cam, split)
            by_frame = {f: g[["x1", "y1", "x2", "y2", "score"]].to_numpy() for f, g in boxes.groupby("frame")}
            tracker = tracker_code.new()
            rows = []
            for frame in range(first, last + 1):         # every frame, also the ones without cars
                for track_id, x1, y1, x2, y2 in tracker_code.update(tracker, by_frame.get(frame, np.empty((0, 5)))):
                    rows.append([frame, track_id, x1, y1, x2, y2])
            pd.DataFrame(rows, columns=["frame", "track_id", "x1", "y1", "x2", "y2"]).to_csv(
                RUN / split / f"{cam}.csv", index=False)
            print(split, cam, "done:", len(rows), "boxes")


if __name__ == "__main__":
    main()
