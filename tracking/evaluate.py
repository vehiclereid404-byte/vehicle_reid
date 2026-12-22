"""Grades the tracks of the run in settings.py against the answer key (dataset/tracking), for example
    python tracking/evaluate.py val
IDF1: how much of the time each car carries its own ID (1 = perfect). ID switches: how often a car's ID changed."""
import json
import sys

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from settings import CAMS, DATASET, RUN, SPLITS

BOX = ["x1", "y1", "x2", "y2"]
ROAD = json.loads((DATASET / "road_area" / "regions.json").read_text())   # road area polygons per camera


def load_truth(cam, split):
    """The answer key of one camera in one split: frame, car, x1, y1, x2, y2."""
    first, last = SPLITS.loc[split]
    t = pd.read_csv(DATASET / "tracking" / f"{cam}.csv")
    t = t[(t.frame >= first) & (t.frame <= last)]
    return pd.DataFrame({"frame": t.frame, "car": t.track_id, "x1": t.x, "y1": t.y, "x2": t.x + t.w, "y2": t.y + t.h})


def overlaps(a, b):
    """Overlap (shared area / combined area) of every box in a with every box in b."""
    w = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    h = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return w * h / (area_a[:, None] + area_b[None, :] - w * h)


def count(truth, tracks, min_overlap=0.5):
    """Counts what the scores need, frame by frame."""
    matched, close = [], []                       # one-to-one pairs per frame; every pair that overlaps enough
    tracks_by_frame = dict(tuple(tracks.groupby("frame")))
    for frame, t in truth.groupby("frame"):
        h = tracks_by_frame.get(frame)
        if h is None:
            continue
        o = overlaps(t[BOX].to_numpy(), h[BOX].to_numpy())
        for r, c in zip(*np.nonzero(o >= min_overlap)):
            close.append((t.car.iloc[r], h.track_id.iloc[c]))
        for r, c in zip(*linear_sum_assignment(-o)):          # the pairing with the largest total overlap
            if o[r, c] >= min_overlap:
                matched.append((frame, t.car.iloc[r], h.track_id.iloc[c]))
    matched = pd.DataFrame(matched, columns=["frame", "car", "track_id"]).sort_values(["car", "frame"])

    # ID switch: a car is matched to a different tracker ID than the last time it was matched
    before = matched.groupby("car").track_id.shift()
    switches = int((before.notna() & (matched.track_id != before)).sum())

    # IDF1: give every car one tracker ID for the whole video, the pairing that agrees most often
    together = pd.DataFrame(close, columns=["car", "track_id"]).value_counts().unstack(fill_value=0).to_numpy()
    rows, cols = linear_sum_assignment(-together)
    return {"true boxes": len(truth), "tracker boxes": len(tracks), "matched": len(matched),
            "id matched": int(together[rows, cols].sum()), "switches": switches,
            "cars": truth.car.nunique(), "tracker IDs": tracks.track_id.nunique()}


def scores(c):
    """IDF1 with its two halves IDP and IDR, MOTA, and the counts behind them.
    FN (false negatives) = true boxes with no tracker box on them (missed boxes);
    FP (false positives) = tracker boxes on no true box (false boxes)."""
    fn, fp = c["true boxes"] - c["matched"], c["tracker boxes"] - c["matched"]
    return {"IDF1": round(2 * c["id matched"] / (c["true boxes"] + c["tracker boxes"]), 4),
            "IDP": round(c["id matched"] / max(c["tracker boxes"], 1), 4),   # of the tracker's boxes: share with the right ID
            "IDR": round(c["id matched"] / max(c["true boxes"], 1), 4),      # of the true boxes: share with the right ID
            "MOTA": round(1 - (fn + fp + c["switches"]) / c["true boxes"], 4),
            "ID switches": c["switches"], "FP": fp, "FN": fn,
            "cars": c["cars"], "tracker IDs": c["tracker IDs"]}


def best_overlap(a, b):
    """For each box in a, its largest overlap with a box of b in the same frame (0 if there is none)."""
    b_by_frame = {f: g[BOX].to_numpy() for f, g in b.groupby("frame")}
    best = pd.Series(0.0, index=a.index)
    for frame, g in a.groupby("frame"):
        if frame in b_by_frame:
            best[g.index] = overlaps(g[BOX].to_numpy(), b_by_frame[frame]).max(axis=1)
    return best.to_numpy()


def on_road(boxes, cam):
    """True for boxes whose bottom-centre (where the car touches the ground) is inside the camera's road area."""
    polygons = [np.array(p, np.float32) for p in ROAD[cam]]
    return np.array([any(cv2.pointPolygonTest(p, ((b.x1 + b.x2) / 2, b.y2), False) >= 0 for p in polygons)
                     for b in boxes.itertuples()], dtype=bool)


def load_others(cam, split, truth):
    """Labelled cars that are not tracked cars (parked cars, other traffic): the label boxes of every frame
    that overlap no tracked car."""
    first, last = SPLITS.loc[split]
    b = pd.read_csv(DATASET / "detection" / "every_frame" / f"{cam}.csv")    # frame, x, y, w, h, cls
    b = b[(b.frame >= first) & (b.frame <= last)]
    b = pd.DataFrame({"frame": b.frame, "x1": b.x, "y1": b.y, "x2": b.x + b.w, "y2": b.y + b.h})
    return b[best_overlap(b, truth) < 0.5]


def select(truth, tracks, others, cam, min_overlap=0.5):
    """The fair part: the tracked cars on the road, and the tracker boxes on the road, without the ones
    that sit on another car (a parked car, other traffic): those are neither right nor wrong."""
    truth, tracks = truth[on_road(truth, cam)], tracks[on_road(tracks, cam)]
    on_tracked_car = best_overlap(tracks, truth) >= min_overlap
    on_other_car = best_overlap(tracks, others) >= min_overlap
    return truth, tracks[on_tracked_car | ~on_other_car]


def main():
    run = RUN.with_name(RUN.name + "_stitched") if "--stitched" in sys.argv else RUN
    print("run:", run.name)
    for split in [a for a in sys.argv[1:] if not a.startswith("--")] or ["val"]:
        counts = {"all boxes": {}, "on the road, other cars left out (main)": {}}
        for cam in CAMS:
            truth, tracks = load_truth(cam, split), pd.read_csv(run / split / f"{cam}.csv")
            counts["all boxes"][cam] = count(truth, tracks)
            counts["on the road, other cars left out (main)"][cam] = count(
                *select(truth, tracks, load_others(cam, split, truth), cam))
        for name, c in counts.items():
            c["all cameras"] = {k: sum(x[k] for x in c.values()) for k in c["cam01"]}
            print(f"\n{split}, {name}")
            print(pd.DataFrame.from_dict({cam: scores(x) for cam, x in c.items()}, orient="index").to_string())


if __name__ == "__main__":
    main()