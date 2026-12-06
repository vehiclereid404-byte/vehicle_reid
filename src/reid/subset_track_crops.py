"""Crop index for gt tracks of the val window, built from the existing ReID-subset images (no videos needed).

    python -m src.reid.subset_track_crops

Writes data/interim/track_crops_subset/index.csv in the schema of cut_track_crops (tracks,cam,track_id,frame,w,h,path),
so src.reid.embed_tracks can read it unchanged, and skipped.csv (gt tracks of the window without any crop, and why).

How it relates to cut_track_crops (the reference, which cuts crops from the 4K videos):
- Same crop rule: every ReID-subset crop is the SCT box img[int(y1):int(y2), int(x1):int(x2)] at a 1-based frame
  (checked here: each crop must sit on a gt box of the same cam/frame/track_id, size within 1 px).
- Same frame choice: pick_frames (K = 8 spread over the track, boxes >= 47x35 preferred), but only among the frames
  that have a ReID-subset crop. The subset covers part of a track's life (median 63-92% per camera), not every frame.
- Tracks without any subset crop get no embedding; they are listed in skipped.csv.

Only path/cam/frame/track_id/w/h of crops.csv are read: no global_id/vehicle_id/split labels (those are for scoring).
The val window holds no ReID training vehicle (reports/metrics/reid_split_gt.json: train_vehicles_in_val_window = 0).
The test window is refused here on purpose; its crops come from cut_track_crops (videos) when test is unlocked.
"""
import argparse

import pandas as pd

from src.common.config import ROOT, load_params
from src.data.parked import parked_track_ids
from src.reid.cut_track_crops import pick_frames

CAMS = ["cam01", "cam02", "cam03", "cam04"]
OUT = ROOT / "data/interim/track_crops_subset"
MAX_SIZE_DIFF_PX = 1.0   # crop size vs gt box size: int() truncation of both corners


def build_index(crops: pd.DataFrame, tracks: dict[str, pd.DataFrame], first: int, last: int,
                name: str = "gt") -> tuple[pd.DataFrame, pd.DataFrame]:
    """crops: path,cam,frame,track_id,w,h; tracks: cam -> contract tracks (frame,track_id,x,y,w,h,...).

    Returns (index, skipped). Raises if a crop does not sit on a gt box of the same cam/frame/track_id.
    """
    crops = crops.loc[crops.frame.between(first, last), ["path", "cam", "frame", "track_id", "w", "h"]]
    crops = crops.drop_duplicates(["cam", "frame", "track_id"])          # one image per box
    index, skipped = [], []
    for cam in sorted(tracks):
        t = tracks[cam]
        t = t.loc[t.frame.between(first, last)].drop_duplicates(["frame", "track_id"])
        boxes = t.merge(crops[crops.cam == cam], on=["frame", "track_id"], how="inner", suffixes=("", "_crop"))
        n_cam_crops = int((crops.cam == cam).sum())
        if len(boxes) != n_cam_crops:
            raise ValueError(f"{cam}: {n_cam_crops - len(boxes)} crops have no gt box with the same frame/track_id")
        off = ((boxes.w - boxes.w_crop).abs() > MAX_SIZE_DIFF_PX) | ((boxes.h - boxes.h_crop).abs() > MAX_SIZE_DIFF_PX)
        if off.any():
            raise ValueError(f"{cam}: {int(off.sum())} crops differ from their gt box by more than {MAX_SIZE_DIFF_PX} px")
        boxes = boxes.assign(x1=boxes.x, y1=boxes.y, x2=boxes.x + boxes.w, y2=boxes.y + boxes.h)
        for track_id, b in boxes.groupby("track_id"):
            p = pick_frames(b)
            index.append(pd.DataFrame({"tracks": name, "cam": cam, "track_id": track_id, "frame": p.frame,
                                       "w": p.w_crop.astype(int), "h": p.h_crop.astype(int), "path": p.path}))
        parked = parked_track_ids(t)
        for track_id, g in t[~t.track_id.isin(boxes.track_id)].groupby("track_id"):
            edge = g.frame.min() == first or g.frame.max() == last
            skipped.append({"tracks": name, "cam": cam, "track_id": track_id, "first_frame": int(g.frame.min()),
                            "last_frame": int(g.frame.max()), "frames": len(g), "median_w": float(g.w.median()),
                            "median_h": float(g.h.median()), "parked": track_id in parked,
                            "at_window_edge": bool(edge), "reason": "no ReID-subset crop for this track in the window"})
    index = pd.concat(index).sort_values(["tracks", "cam", "track_id", "frame"]).reset_index(drop=True)
    skipped = pd.DataFrame(skipped, columns=["tracks", "cam", "track_id", "first_frame", "last_frame", "frames",
                                             "median_w", "median_h", "parked", "at_window_edge", "reason"])
    return index, skipped


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--window", choices=["val"], default="val", help="test stays locked (see module docstring)")
    args = ap.parse_args()
    first, last = load_params()["det_split"]["windows"][args.window]
    crops = pd.read_csv(ROOT / "outputs/reid_split/gt/crops.csv", usecols=["path", "cam", "frame", "track_id", "w", "h"])
    tracks = {cam: pd.read_csv(ROOT / f"outputs/tracks/gt/{cam}.csv") for cam in CAMS}
    index, skipped = build_index(crops, tracks, first, last)
    missing = [p for p in index.path if not (ROOT / p).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} crop images missing, e.g. {missing[0]}")
    OUT.mkdir(parents=True, exist_ok=True)
    index.to_csv(OUT / "index.csv", index=False, lineterminator="\n")
    skipped.to_csv(OUT / "skipped.csv", index=False, lineterminator="\n")
    print(index.groupby("cam").agg(tracks=("track_id", "nunique"), crops=("path", "size")))
    print(f"window {args.window} frames {first}-{last}: {len(skipped)} gt tracks skipped -> {(OUT / 'skipped.csv').relative_to(ROOT)}")
