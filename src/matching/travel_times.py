"""Travel-time windows between cameras, fitted on the TRAIN window only (gt tracks + gt global ids).

    python -m src.matching.travel_times

Writes models/matching/travel_times_train.json. Matching on val/test reads this prior; it never reads val/test gt ids.

Which moments are compared: for two tracks of one vehicle on different cameras, ordered by first frame, the gap is
    later.first_frame - earlier.last_frame      (exit of the earlier camera -> entry of the later camera)
in frames (15 fps, cameras synchronised, docs/pipeline_contract.md). A negative gap would mean overlapping views;
the train window has none between neighbouring cameras.

Window per ordered camera pair: [q05 - 5 s, q95 + 15 s] of the train gaps. The upper margin is wider because
vehicles sometimes stop (long right tail). Pairs never seen in train get no window (= incompatible in time mode).
These margins are a fixed, untuned choice; they are not fitted on val.
"""
import itertools
import json

import numpy as np
import pandas as pd

from src.common.config import ROOT, load_params

CAMS = ["cam01", "cam02", "cam03", "cam04"]
FPS = 15
LO_MARGIN_S, HI_MARGIN_S = 5, 15
OUT = ROOT / "models/matching/travel_times_train.json"


def track_spans(tracks: dict[str, pd.DataFrame], first: int, last: int) -> pd.DataFrame:
    """cam, track_id, first, last, frames of every track with a row in [first, last] (rows cut to the window)."""
    out = []
    for cam, t in tracks.items():
        t = t[t.frame.between(first, last)]
        s = t.groupby("track_id").frame.agg(first="min", last="max", frames="size").reset_index()
        out.append(s.assign(cam=cam))
    return pd.concat(out, ignore_index=True)[["cam", "track_id", "first", "last", "frames"]]


def gt_gaps(spans: pd.DataFrame, global_ids: pd.DataFrame) -> pd.DataFrame:
    """Exit->entry gaps of every pair of tracks of one multi-camera vehicle on different cameras."""
    s = spans.merge(global_ids, on=["cam", "track_id"])
    s = s[s.global_id < 10000]                                   # >= 10000: single-camera vehicle (contract)
    rows = []
    for _, d in s.sort_values(["first", "cam"]).groupby("global_id"):
        for a, b in itertools.combinations(d.itertuples(), 2):
            if a.cam != b.cam:
                rows.append({"src": a.cam, "dst": b.cam, "gap": b.first - a.last})
    return pd.DataFrame(rows)


def fit_windows(gaps: pd.DataFrame) -> dict:
    pairs = {}
    for (src, dst), d in gaps.groupby(["src", "dst"]):
        q05, q50, q95 = np.percentile(d.gap, [5, 50, 95])
        pairs[f"{src}->{dst}"] = {"n": int(len(d)), "min": int(d.gap.min()), "q05": float(q05), "q50": float(q50),
                                  "q95": float(q95), "max": int(d.gap.max()),
                                  "lo": float(max(0.0, q05 - LO_MARGIN_S * FPS)), "hi": float(q95 + HI_MARGIN_S * FPS)}
    return pairs


if __name__ == "__main__":
    first, last = load_params()["det_split"]["windows"]["train"]
    tracks = {cam: pd.read_csv(ROOT / f"outputs/tracks/gt/{cam}.csv") for cam in CAMS}
    spans = track_spans(tracks, first, last)
    gaps = gt_gaps(spans, pd.read_csv(ROOT / "outputs/matching/gt/global_ids.csv"))
    pairs = fit_windows(gaps)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"fps": FPS, "fitted_on": f"train window frames {first}-{last}, gt tracks and gt global ids",
                               "gap": "later.first_frame - earlier.last_frame", "lo_margin_s": LO_MARGIN_S,
                               "hi_margin_s": HI_MARGIN_S, "pairs": pairs}, indent=1) + "\n")
    for k, v in pairs.items():
        print(f"{k}: n={v['n']:3d} median {v['q50'] / FPS:5.1f} s  window [{v['lo'] / FPS:5.1f}, {v['hi'] / FPS:5.1f}] s")
    print(OUT.relative_to(ROOT))
