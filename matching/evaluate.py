"""Grades the matching: every vehicle should carry one ID on all four cameras.
IDF1: how much of the time each vehicle carries its own ID, over all cameras (1 = perfect). For example
    python matching/evaluate.py val"""
import importlib.util
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from settings import CAMS, DATASET, ROOT, RUN, SPLITS, TRACKS

BOX = ["x1", "y1", "x2", "y2"]
spec = importlib.util.spec_from_file_location("tracking_evaluate", ROOT / "tracking" / "evaluate.py")
tracking = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tracking)                       # tracking's fair part: select() and load_others()


def load_truth(split):
    """The answer key of all cameras in one split: cam, frame, vehicle, x1, y1, x2, y2."""
    first, last = SPLITS.loc[split]
    ids = pd.read_csv(DATASET / "cross_camera" / "global_ids.csv")          # cam, track_id, global_id
    rows = []
    for cam in CAMS:
        t = pd.read_csv(DATASET / "tracking" / f"{cam}.csv")
        t = t[(t.frame >= first) & (t.frame <= last)].merge(ids[ids.cam == cam], on="track_id")
        rows.append(pd.DataFrame({"cam": cam, "frame": t.frame, "vehicle": t.global_id,
                                  "x1": t.x, "y1": t.y, "x2": t.x + t.w, "y2": t.y + t.h}))
    return pd.concat(rows, ignore_index=True)


def load_tracks(split):
    """The tracks to be matched, all cameras in one split: cam, frame, track_id, x1, y1, x2, y2.
    TRACKS in settings.py says which: the perfect tracks of the answer key, or a tracking run's."""
    first, last = SPLITS.loc[split]
    rows = []
    for cam in CAMS:
        if TRACKS == "labels":
            t = pd.read_csv(DATASET / "tracking" / f"{cam}.csv")
            t = t[(t.frame >= first) & (t.frame <= last)]
            t = pd.DataFrame({"frame": t.frame, "track_id": t.track_id,
                              "x1": t.x, "y1": t.y, "x2": t.x + t.w, "y2": t.y + t.h})
        else:
            t = pd.read_csv(ROOT / "runs" / TRACKS / split / f"{cam}.csv")      # frame, track_id, x1, y1, x2, y2
        rows.append(t.assign(cam=cam))
    return pd.concat(rows, ignore_index=True)


def overlaps(a, b):
    """Overlap (shared area / combined area) of every box in a with every box in b."""
    w = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    h = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return w * h / (area_a[:, None] + area_b[None, :] - w * h)


def evaluate(truth, guess, min_overlap=0.5):
    """IDF1 over all cameras. truth and guess: cam, frame, vehicle, x1, y1, x2, y2.
    Each true vehicle is paired with the one guessed ID it shares the most boxes with (every guessed ID is used
    once); the boxes they share are counted right."""
    together = []                                       # (true vehicle, guessed ID) of every pair of boxes that overlap
    guess_by_frame = dict(tuple(guess.groupby(["cam", "frame"])))
    for key, t in truth.groupby(["cam", "frame"]):
        g = guess_by_frame.get(key)
        if g is not None:
            o = overlaps(t[BOX].to_numpy(), g[BOX].to_numpy())
            together += [(t.vehicle.iloc[r], g.vehicle.iloc[c]) for r, c in zip(*np.nonzero(o >= min_overlap))]
    counts = pd.DataFrame(together, columns=["vehicle", "guess"]).value_counts().unstack(fill_value=0).to_numpy()
    rows, cols = linear_sum_assignment(-counts)
    right = int(counts[rows, cols].sum())
    return {"IDF1": round(2 * right / (len(truth) + len(guess)), 4),
            "true vehicles": truth.vehicle.nunique(), "guessed vehicles": guess.vehicle.nunique()}


def fair(truth, guess, split):
    """Tracking's fair part, camera by camera: only the road; guessed boxes on parked cars and other traffic left out."""
    parts = []
    for cam in CAMS:
        t, g = truth[truth.cam == cam], guess[guess.cam == cam]
        parts.append(tracking.select(t, g, tracking.load_others(cam, split, t), cam))
    return pd.concat(t for t, _ in parts), pd.concat(g for _, g in parts)


def main():
    print("run:", RUN.name)
    for split in sys.argv[1:] or ["val"]:
        truth = load_truth(split)
        guess = load_tracks(split).merge(pd.read_csv(RUN / f"{split}.csv"), on=["cam", "track_id"])
        print(split, "all boxes", evaluate(truth, guess))
        print(split, "on the road, other cars left out (main)", evaluate(*fair(truth, guess, split)))


if __name__ == "__main__":
    main()
