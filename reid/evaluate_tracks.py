"""Grades the track fingerprints (reid/fingerprint_tracks.py) like the photos: each track searches the tracks of the
OTHER cameras for the same vehicle. mAP: are all the right tracks near the top. Rank-1: is the first one right.
For example
    python reid/evaluate_tracks.py labels val                               the perfect tracks
    REID_RUN=osnet_x025_e20 python reid/evaluate_tracks.py botsort_on_rfdetr_medium_1280 val test

The true vehicle of a tracker track: in every frame its box is paired with at most one label box (overlap at least 0.5,
best overlap first); the track takes the label track it is paired with in most of its frames, if that covers at least
half of its frames. A track without one (a parked car, a false box, a mix of cars) is never a query, but stays in the
search as a distractor. Ported from src/evaluation/assign_gt_ids.py + reid_track_eval.py (branch reid/build-split)."""
import sys

import numpy as np
import pandas as pd
from fingerprint_tracks import CAMS, load_tracks
from settings import ROOT, RUN

MIN_OVERLAP, MIN_SHARE = 0.5, 0.5     # box overlap to pair two boxes; share of a track's frames to take that vehicle


def overlaps(a, b):
    """Overlap (shared area / combined area) of every box in a with every box in b (x1, y1, x2, y2)."""
    w = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    h = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return w * h / (area_a[:, None] + area_b[None, :] - w * h)


def label_tracks(tracks, cam, split):
    """The label track each tracker track of one camera belongs to: track_id -> label track_id (NaN if none)."""
    mine, truth = load_tracks(tracks, cam, split), load_tracks("labels", cam, split)
    truth_by_frame = dict(list(truth.groupby("frame")))
    pairs = []
    for frame, m in mine.groupby("frame"):
        if frame not in truth_by_frame:
            continue
        t = truth_by_frame[frame]
        o = overlaps(m[["x1", "y1", "x2", "y2"]].to_numpy(), t[["x1", "y1", "x2", "y2"]].to_numpy())
        used_m, used_t = set(), set()
        for i, j in zip(*np.unravel_index(np.argsort(-o, axis=None), o.shape)):    # best overlap first
            if o[i, j] < MIN_OVERLAP:
                break
            if i not in used_m and j not in used_t:
                used_m.add(i), used_t.add(j)
                pairs.append((m.track_id.iloc[i], t.track_id.iloc[j]))
    votes = pd.DataFrame(pairs, columns=["track_id", "label"]).value_counts().rename("frames").reset_index()
    best = votes.sort_values("frames", ascending=False).drop_duplicates("track_id").set_index("track_id")
    share = best.frames / mine.groupby("track_id").size()
    return best.label.where(share >= MIN_SHARE)


def evaluate(fingerprints, vehicle, cam):
    """mAP and Rank-1 over the tracks whose vehicle is also on another camera. vehicle: < 0 = no vehicle."""
    f = fingerprints / np.linalg.norm(fingerprints, axis=1, keepdims=True)
    similarity = f @ f.T
    aps, first_right = [], []
    for i in np.flatnonzero(vehicle >= 0):
        other = cam != cam[i]                                              # only the other cameras compete
        right = (vehicle[other] == vehicle[i])[np.argsort(-similarity[i, other])]
        if not right.any():
            continue                                                       # this vehicle is on one camera only
        position = np.flatnonzero(right) + 1
        aps.append(np.mean(np.arange(1, len(position) + 1) / position))
        first_right.append(right[0])
    return {"mAP": round(float(np.mean(aps)), 4), "Rank-1": round(float(np.mean(first_right)), 4),
            "queries": len(aps)}


def main():
    tracks, splits = sys.argv[1], sys.argv[2:] or ["val"]
    ids = pd.read_csv(ROOT / "dataset" / "cross_camera" / "global_ids.csv").set_index(["cam", "track_id"]).global_id
    print("run:", RUN.name, "tracks:", tracks)
    for split in splits:
        saved = np.load(RUN / "tracks" / tracks / f"{split}.npz")         # cam, track_id, fingerprint
        cam, track_id = saved["cam"], saved["track_id"]
        if tracks == "labels":
            label = pd.Series(track_id, dtype=float)
        else:
            label = pd.concat([label_tracks(tracks, c, split).reindex(track_id[cam == c]) for c in CAMS])
            label = pd.Series(label.to_numpy())                            # same order as the fingerprints
        vehicle = np.array([ids.get((c, int(t)), np.nan) if t == t else np.nan for c, t in zip(cam, label)])
        no_vehicle = np.isnan(vehicle)
        vehicle[no_vehicle] = -1 - np.arange(no_vehicle.sum())             # each its own: never right for anyone
        print(split, evaluate(saved["fingerprint"], vehicle.astype(int), cam),
              f"tracks: {len(cam)}, without a vehicle: {no_vehicle.sum()}")


if __name__ == "__main__":
    main()
