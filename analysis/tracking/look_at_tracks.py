"""Looks at the tracking labels: how many cars, how long they stay in view, how often a car is
hidden for a while (a gap), and how much its box overlaps with its box in the previous frame."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]          # the project folder
DATASET = ROOT / "dataset"
SPLITS = pd.read_csv(DATASET / "splits.csv")        # split, first_frame, last_frame
CAMS = ["cam01", "cam02", "cam03", "cam04"]
FPS = 15

rows = []
for cam in CAMS:
    tracks = pd.read_csv(DATASET / "tracking" / f"{cam}.csv")      # frame, track_id, x, y, w, h, cls
    for s in SPLITS.itertuples():
        t = tracks[(tracks.frame >= s.first_frame) & (tracks.frame <= s.last_frame)]
        t = t.sort_values(["track_id", "frame"])
        prev = t.groupby("track_id")[["frame", "x", "y", "w", "h"]].shift()   # the same car's previous row

        # gaps: the car's previous row is more than 1 frame back
        step = t.frame - prev.frame
        gaps = step[step > 1] - 1                                   # missing frames in each gap

        # overlap of the box with the same car's box one frame earlier
        nxt = step == 1
        a, b = t[nxt], prev[nxt]
        w = (np.minimum(a.x + a.w, b.x + b.w) - np.maximum(a.x, b.x)).clip(lower=0)
        h = (np.minimum(a.y + a.h, b.y + b.h) - np.maximum(a.y, b.y)).clip(lower=0)
        overlap = w * h / (a.w * a.h + b.w * b.h - w * h)

        seconds = t.groupby("track_id").frame.agg(lambda f: (f.max() - f.min() + 1) / FPS)
        rows.append({
            "cam": cam, "split": s.split,
            "tracks": t.track_id.nunique(),
            "max cars at once": t.groupby("frame").size().max(),
            "median seconds in view": round(seconds.median(), 1),
            "tracks with a gap": t.loc[step > 1, "track_id"].nunique(),
            "longest gap (frames)": int(gaps.max()) if len(gaps) else 0,
            "median overlap with previous frame": round(overlap.median(), 2),
            "% steps with overlap < 0.5": round(100 * (overlap < 0.5).mean(), 1),
        })

print(pd.DataFrame(rows).to_string(index=False))
