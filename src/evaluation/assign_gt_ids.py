"""Give each predicted track the identity of the gt track it overlaps most (test window), for scoring.

    python -m src.evaluation.assign_gt_ids --tracks botsort

Per camera and frame, predicted and gt boxes are paired one-to-one by IoU (greedy, highest IoU first, IoU >= 0.5). A predicted track
gets the gt track it is paired with on most of its frames, if that covers >= 50% of its frames; else no label.
Writes data/interim/track_gt_ids/<tracks>.csv:
    cam,track_id,frames,gt_track_id,matched_frames,overlap,global_id,vehicle_id,status
status: ok | low_overlap (best gt track < 50% of the frames) | no_overlap (never paired: parked car, false box).
"""
import argparse

import numpy as np
import pandas as pd

from src.common.config import ROOT, load_params
from src.reid.cut_track_crops import TRACKS, load_tracks

CAMS = ["cam01", "cam02", "cam03", "cam04"]
MIN_IOU, MIN_OVERLAP = 0.5, 0.5


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(n, 4) x (m, 4) boxes x1,y1,x2,y2 -> (n, m) intersection over union."""
    iw = np.clip(np.minimum(a[:, None, 2], b[:, 2]) - np.maximum(a[:, None, 0], b[:, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, None, 3], b[:, 3]) - np.maximum(a[:, None, 1], b[:, 1]), 0, None)
    inter = iw * ih
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b) - inter)


def pair(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One-to-one pairs of an IoU matrix, greedily: the highest IoU first, each row and column used once."""
    rows, cols = [], []
    for r, c in zip(*np.unravel_index(np.argsort(-m, axis=None), m.shape)):
        if m[r, c] < MIN_IOU:
            break
        if r not in rows and c not in cols:
            rows.append(r); cols.append(c)
    return np.array(rows, int), np.array(cols, int)


def assign_camera(pred: pd.DataFrame, gt: pd.DataFrame) -> pd.DataFrame:
    # 1. Pair boxes frame by frame: each gt box goes to at most one predicted box and vice versa.
    pairs = []
    gt_by_frame = dict(list(gt.groupby("frame")))
    for f, p in pred.groupby("frame"):
        if f not in gt_by_frame:
            continue
        g = gt_by_frame[f]
        m = iou(p[["x1", "y1", "x2", "y2"]].values, g[["x1", "y1", "x2", "y2"]].values)
        r, c = pair(m)
        pairs.append(pd.DataFrame({"track_id": p.track_id.values[r], "gt_track_id": g.track_id.values[c]}))
    pairs = pd.concat(pairs)

    # 2. Vote: per predicted track, the gt track it was paired with most often.
    votes = pairs.value_counts().rename("matched_frames").reset_index()
    best = votes.sort_values("matched_frames", ascending=False).drop_duplicates("track_id")
    out = pred.groupby("track_id").size().rename("frames").reset_index().merge(best, how="left")
    out["matched_frames"] = out.matched_frames.fillna(0).astype(int)
    out["overlap"] = (out.matched_frames / out.frames).round(3)
    out["status"] = np.where(out.matched_frames == 0, "no_overlap",
                             np.where(out.overlap >= MIN_OVERLAP, "ok", "low_overlap"))
    out.loc[out.status != "ok", "gt_track_id"] = np.nan
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", default="botsort", choices=[k for k in TRACKS if k != "gt"])
    args = ap.parse_args()
    first, last = load_params()["det_split"]["windows"]["test"]

    out = pd.concat([assign_camera(load_tracks(str(TRACKS[args.tracks]).format(cam=cam), first, last),
                                   load_tracks(str(TRACKS["gt"]).format(cam=cam), first, last)).assign(cam=cam)
                     for cam in CAMS])

    # 3. gt track -> identity: global_id, and the corrected vehicle_id of the ReID split where it has one.
    gid = pd.read_csv(ROOT / "outputs/matching/gt/global_ids.csv").rename(columns={"track_id": "gt_track_id"})
    vid = (pd.read_csv(ROOT / "outputs/reid_split/gt/crops.csv")[["cam", "track_id", "vehicle_id"]]
           .drop_duplicates().rename(columns={"track_id": "gt_track_id"}))
    out = out.merge(gid, how="left").merge(vid, how="left")
    out["vehicle_id"] = out.vehicle_id.fillna(out.global_id)
    cols = ["cam", "track_id", "frames", "gt_track_id", "matched_frames", "overlap", "global_id", "vehicle_id", "status"]
    out = out[cols].astype({"gt_track_id": "Int64", "global_id": "Int64", "vehicle_id": "Int64"})

    path = ROOT / f"data/interim/track_gt_ids/{args.tracks}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.sort_values(["cam", "track_id"]).to_csv(path, index=False, lineterminator="\n")
    print(path.relative_to(ROOT))
    print(out.groupby(["cam", "status"]).size().unstack(fill_value=0))

    # 4. Coverage: gt tracks of multi-camera vehicles (the step-5 queries) that no predicted track got.
    gt = pd.concat([load_tracks(str(TRACKS["gt"]).format(cam=c), first, last)[["track_id"]]
                    .drop_duplicates().assign(cam=c) for c in CAMS]).rename(columns={"track_id": "gt_track_id"})
    gt = gt.merge(gid, how="left").merge(vid, how="left")
    gt["vehicle_id"] = gt.vehicle_id.fillna(gt.global_id)
    multi = gt[gt.vehicle_id.isin(gt.groupby("vehicle_id").cam.nunique().loc[lambda n: n >= 2].index)]
    hit = multi.merge(out[out.status == "ok"][["cam", "gt_track_id"]].drop_duplicates(), how="inner")
    print(f"gt tracks of multi-camera vehicles: {len(multi)}, covered by a predicted track: {len(hit)}")
    print(f"gt tracks with 2+ predicted tracks (broken tracks): "
          f"{(out[out.status == 'ok'].groupby(['cam', 'gt_track_id']).size() >= 2).sum()}")
