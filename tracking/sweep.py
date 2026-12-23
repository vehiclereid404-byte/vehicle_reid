"""Rank ByteTrack and stitching settings by validation IDF1 on the road.
    python tracking/sweep.py
    python tracking/sweep.py --quick
Tracks stay in memory. Only the results table is written to work/.
"""
import itertools
import sys
import time

import numpy as np
import pandas as pd
from evaluate import count, load_others, load_truth, scores, select
from settings import BOXES, CAMS, ROOT, SPLITS
from track import load_boxes
from trackers import bytetrack
import stitch

SPLIT = "val"
GRID = {                                    # every combination of these values is tried (36)
    ("HIGH", "NEW_TRACK"): [(0.4, 0.5), (0.5, 0.6), (0.6, 0.7)],     # sure-box and new-car thresholds go together
    "MATCH": [0.8, 0.9],
    "LOST_SECONDS": [1.0, 2.0, 3.0],
    "SHOW_NEW": [False, True],
}
QUICK_GRID = {("HIGH", "NEW_TRACK"): [(0.5, 0.6)], "MATCH": [0.8], "LOST_SECONDS": [1.0, 2.0], "SHOW_NEW": [False]}
STITCH_GRID = {
    "MAX_GAP": [15, 30, 45],
    "MAX_DIST_W": [2.0, 4.0, 6.0],
    "EDGE": [5, 10, 20]
}

QUICK_STITCH_GRID = {"MAX_GAP": [15, 30], "MAX_DIST_W": [4.0], "EDGE": [10]}


def run_tracker(by_frame, first, last):
    """ByteTrack with the current settings on one camera; returns the tracks as evaluate.py reads them."""
    tracker, rows = bytetrack.new(), []
    for frame in range(first, last + 1):
        for track_id, x1, y1, x2, y2 in bytetrack.update(tracker, by_frame.get(frame, np.empty((0, 5)))):
            rows.append([frame, track_id, x1, y1, x2, y2])
    return pd.DataFrame(rows, columns=["frame", "track_id", "x1", "y1", "x2", "y2"])


def evaluate_tracks(tracks, selected):
    # Stitching changes only IDs, so the same rows qualify for scoring every time.
    per_cam = {}
    for cam, (truth, rows) in selected.items():
        per_cam[cam] = count(truth, tracks[cam].loc[rows])
    total = scores({k: sum(c[k] for c in per_cam.values()) for k in per_cam[CAMS[0]]})
    return {**total, **{f"IDF1 {cam}": scores(c)["IDF1"] for cam, c in per_cam.items()}}


def main():
    quick = "--quick" in sys.argv
    grid = QUICK_GRID if quick else GRID
    stitch_grid = QUICK_STITCH_GRID if quick else STITCH_GRID
    stitch_combos = [dict(zip(stitch_grid, values)) for values in itertools.product(*stitch_grid.values())]

    data = {}
    for cam in CAMS:
        boxes = load_boxes(cam, SPLIT)
        truth = load_truth(cam, SPLIT)
        by_frame = {f: g[["x1", "y1", "x2", "y2", "score"]].to_numpy() for f, g in boxes.groupby("frame")}
        data[cam] = by_frame, truth, load_others(cam, SPLIT, truth)

    combos = []
    for values in itertools.product(*grid.values()):
        combo = {}
        for name, value in zip(grid, values):
            combo.update(zip(name, value) if isinstance(name, tuple) else [(name, value)])
        combos.append(combo)
    first, last = SPLITS.loc[SPLIT]
    print(f"{len(combos)} ByteTrack x {len(stitch_combos)} stitching settings on {SPLIT}, boxes: {BOXES}")

    results = []
    for i, combo in enumerate(combos, 1):
        start = time.time()
        for name, value in combo.items():
            setattr(bytetrack, name, value)     # change the setting at the top of bytetrack.py, for this run only
        # Run ByteTrack once per camera. Stitch the full tracks before scoring the selected rows.
        tracks, selected = {}, {}
        for cam, (by_frame, truth, others) in data.items():
            tracks[cam] = run_tracker(by_frame, first, last)
            road_truth, road_tracks = select(truth, tracks[cam], others, cam)
            selected[cam] = road_truth, road_tracks.index
        raw = evaluate_tracks(tracks, selected)["IDF1"]

        for params in stitch_combos:
            for name, value in params.items():
                setattr(stitch, name, value)
            stitched = {cam: stitch.stitch(t) for cam, t in tracks.items()}
            metrics = evaluate_tracks(stitched, selected)
            gain = round(metrics["IDF1"] - raw, 4)
            results.append({**combo, **params, "raw IDF1": raw, "gain": gain, **metrics})
        print(f"{i}/{len(combos)}  {combo}  raw IDF1 {raw}  ({time.time() - start:.0f} s)")

    table = pd.DataFrame(results).sort_values("IDF1", ascending=False).reset_index(drop=True)
    suffix = "_quick" if quick else ""
    out = ROOT / "work" / f"sweep_bytetrack_stitched_on_{BOXES}{suffix}.csv"
    out.parent.mkdir(exist_ok=True)
    table.to_csv(out, index=False)
    print(f"\n{SPLIT}, on the road, other cars left out (main), best first:")
    print(table.head(10).to_string())
    print("\nsaved:", out)


if __name__ == "__main__":
    main()
