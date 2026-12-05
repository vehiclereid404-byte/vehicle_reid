"""Tries several ByteTrack settings on one split and ranks them by the main IDF1, for example
    python tracking/sweep.py            (val, the boxes of BOXES in settings.py)
    python tracking/sweep.py --quick    (a smaller grid, to check that everything works)
Nothing is saved in runs/: the tracks stay in memory. The table is also saved to work/sweep_bytetrack_on_<boxes>.csv.
Tune on val only. Then put the best settings at the top of trackers/bytetrack.py and run track.py / evaluate.py
once on test."""
import itertools
import sys
import time

import numpy as np
import pandas as pd
from evaluate import count, load_others, load_truth, scores, select
from settings import BOXES, CAMS, ROOT, SPLITS
from track import load_boxes
from trackers import bytetrack

SPLIT = "val"
GRID = {                                    # every combination of these values is tried (36)
    ("HIGH", "NEW_TRACK"): [(0.4, 0.5), (0.5, 0.6), (0.6, 0.7)],     # sure-box and new-car thresholds go together
    "MATCH": [0.8, 0.9],
    "LOST_SECONDS": [1.0, 2.0, 3.0],
    "SHOW_NEW": [False, True],
}
QUICK_GRID = {("HIGH", "NEW_TRACK"): [(0.5, 0.6)], "MATCH": [0.8], "LOST_SECONDS": [1.0, 2.0], "SHOW_NEW": [False]}


def run_tracker(by_frame, first, last):
    """ByteTrack with the current settings on one camera; returns the tracks as evaluate.py reads them."""
    tracker, rows = bytetrack.new(), []
    for frame in range(first, last + 1):
        for track_id, x1, y1, x2, y2 in bytetrack.update(tracker, by_frame.get(frame, np.empty((0, 5)))):
            rows.append([frame, track_id, x1, y1, x2, y2])
    return pd.DataFrame(rows, columns=["frame", "track_id", "x1", "y1", "x2", "y2"])


def main():
    grid = QUICK_GRID if "--quick" in sys.argv else GRID
    combos = []
    for values in itertools.product(*grid.values()):
        combo = {}
        for name, value in zip(grid, values):
            combo.update(zip(name, value) if isinstance(name, tuple) else [(name, value)])
        combos.append(combo)
    first, last = SPLITS.loc[SPLIT]
    print(f"{len(combos)} settings on {SPLIT}, boxes: {BOXES}")

    data = {}                                   # what stays the same for every setting: boxes, answer key
    for cam in CAMS:
        boxes = load_boxes(cam, SPLIT)
        truth = load_truth(cam, SPLIT)
        data[cam] = ({f: g[["x1", "y1", "x2", "y2", "score"]].to_numpy() for f, g in boxes.groupby("frame")},
                     truth, load_others(cam, SPLIT, truth))

    results = []
    for i, combo in enumerate(combos, 1):
        start = time.time()
        for name, value in combo.items():
            setattr(bytetrack, name, value)     # change the setting at the top of bytetrack.py, for this run only
        per_cam = [count(*select(truth, run_tracker(by_frame, first, last), others, cam))
                   for cam, (by_frame, truth, others) in data.items()]
        total = scores({k: sum(c[k] for c in per_cam) for k in per_cam[0]})
        cam_idf1 = {f"IDF1 {cam}": scores(c)["IDF1"] for cam, c in zip(CAMS, per_cam)}
        results.append({**combo, **total, **cam_idf1})
        print(f"{i}/{len(combos)}  {combo}  IDF1 {total['IDF1']}  ({time.time() - start:.0f} s)")

    table = pd.DataFrame(results).sort_values("IDF1", ascending=False).reset_index(drop=True)
    out = ROOT / "work" / f"sweep_bytetrack_on_{BOXES}.csv"
    out.parent.mkdir(exist_ok=True)
    table.to_csv(out, index=False)
    print(f"\n{SPLIT}, on the road, other cars left out (main), best first:")
    print(table.head(10).to_string())
    print("\nsaved:", out)


if __name__ == "__main__":
    main()
