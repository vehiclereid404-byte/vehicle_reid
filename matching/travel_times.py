"""How long vehicles take from one camera to another, measured on the TRAIN split only. The matcher uses these times
to rule out pairs of tracks that could not be the same vehicle (too fast or too slow for that route).
    python matching/travel_times.py
-> matching/travel_times_train.json: an allowed time range ("window") for every ordered camera pair, e.g. cam01->cam02.

Why train only: val is used to choose the matcher's settings and test is graded once at the end, so neither may
shape the windows. (Mila's version of this, src/matching/travel_times.py on branch reid/osnet-cross-camera, follows
the same rule; this file is the same idea in this project's structure.)

What is measured (one number per pair of tracks of the same vehicle on two different cameras):
    gap = the later track's first frame - the earlier track's last frame
i.e. from leaving the first camera's view to appearing in the second one's. All pairs of a vehicle's tracks count,
not only consecutive ones, so cam01->cam03 (passing cam02 on the way) gets its own window too.

The window of a camera pair: from (5th percentile - 5 s) to (95th percentile + 15 s) of its train gaps.
- The percentiles keep the window from being stretched by single odd trips.
- The margins leave room for trips a little faster or slower than any seen in train; the upper one is wider because
  cars sometimes stop or wait (long tail).
- The margins are fixed here, not tuned on val.

The script also prints what Udhay's single window (20-65 s for every neighbouring pair, greedy.py) would be if it
were measured on train only: it was measured on all frames before test, which includes val."""
import itertools
import json

import numpy as np
import pandas as pd
from settings import CAMS, DATASET, ROOT, SPLITS

FPS = 15
LO_MARGIN, HI_MARGIN = 5, 15                        # seconds added below the 5th and above the 95th percentile
OUT = ROOT / "matching" / "travel_times_train.json"


def track_spans(split):
    """First and last frame of every answer-key track in a split: cam, track_id, first, last, global_id.
    A track that crosses the split's edge is cut there, so nothing outside the split is used."""
    first, last = SPLITS.loc[split]
    ids = pd.read_csv(DATASET / "cross_camera" / "global_ids.csv")             # cam, track_id, global_id
    rows = []
    for cam in CAMS:
        t = pd.read_csv(DATASET / "tracking" / f"{cam}.csv")
        t = t[(t.frame >= first) & (t.frame <= last)]
        rows.append(t.groupby("track_id").frame.agg(first="min", last="max").reset_index().assign(cam=cam))
    return pd.concat(rows).merge(ids, on=["cam", "track_id"])


def gaps(spans):
    """One row per pair of tracks of the same vehicle on two different cameras: from (earlier camera), to (later
    camera), gap in frames. Vehicles seen by one camera only (global_id >= 10000) have no pairs."""
    rows = []
    for _, vehicle in spans[spans.global_id < 10000].sort_values(["first", "cam"]).groupby("global_id"):
        for a, b in itertools.combinations(vehicle.itertuples(), 2):       # a starts before b
            if a.cam != b.cam:
                rows.append({"from": a.cam, "to": b.cam, "gap": b.first - a.last})
    return pd.DataFrame(rows)


def windows(gaps):
    """The allowed range of every ordered camera pair, in frames (lo, hi), plus what it is based on."""
    out = {}
    for (src, dst), g in gaps.groupby(["from", "to"]):
        q05, q50, q95 = np.percentile(g.gap, [5, 50, 95])
        out[f"{src}->{dst}"] = {"n": len(g), "min": int(g.gap.min()), "q05": float(q05), "median": float(q50),
                                "q95": float(q95), "max": int(g.gap.max()),
                                "lo": float(max(0.0, q05 - LO_MARGIN * FPS)), "hi": float(q95 + HI_MARGIN * FPS)}
    return out


def udhay_window_on_train(gaps):
    """Udhay's single window covers moves between NEIGHBOURING cameras (cam01-cam02, cam02-cam03, cam03-cam04, both
    directions). On train only: the middle 95% of those gaps, and how many of them 20-65 s keeps."""
    cam = lambda c: int(c[3:])
    seconds = gaps[(gaps["from"].map(cam) - gaps["to"].map(cam)).abs() == 1].gap / FPS
    low, high = np.percentile(seconds, [2.5, 97.5])
    inside = ((seconds >= 20) & (seconds <= 65)).mean()
    return {"n": len(seconds), "middle_95_percent_s": [round(float(low), 1), round(float(high), 1)],
            "share_inside_20_65": round(float(inside), 3)}


def main():
    g = gaps(track_spans("train"))
    pairs = windows(g)
    first, last = SPLITS.loc["train"]
    OUT.write_text(json.dumps({"fps": FPS, "fitted_on": f"train split, frames {first}-{last}, answer-key tracks and ids",
                               "gap": "later track's first frame - earlier track's last frame",
                               "margins_s": [LO_MARGIN, HI_MARGIN], "pairs": pairs}, indent=1) + "\n")
    print("allowed time per camera pair (train split):")
    for pair, w in pairs.items():
        print(f"  {pair}: {w['n']:3d} trips, median {w['median'] / FPS:5.1f} s, "
              f"window {w['lo'] / FPS:5.1f} - {w['hi'] / FPS:5.1f} s")
    print("Udhay's 20-65 s window, checked on train only:", udhay_window_on_train(g))
    print("saved:", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
