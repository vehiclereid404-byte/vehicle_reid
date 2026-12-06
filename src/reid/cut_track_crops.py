"""Cut K crops per track from the camera videos, for one or more sets of tracks in one pass over each video.

    # as before: test window, gt + BoT-SORT tracks -> data/interim/track_crops/ (test is locked)
    python -m src.reid.cut_track_crops cam01 --unlock-test       # one camera
    python -m src.reid.cut_track_crops --unlock-test             # all four

    # a tracking run of the contract (outputs/tracks/<run>/), val window, small check of 3 tracks on cam02:
    python -m src.reid.cut_track_crops cam02 --window val --tracks-run bytetrack_on_rfdetr_medium_1280_val \
        --raw-dir data/external/RoundaboutHD_videos/RoundaboutHD --out data/interim/track_crops_val --limit-tracks 3

Writes <out>/<tracks>/<cam>/<track_id>_<frame>.jpg and <out>/index.csv (tracks,cam,track_id,frame,w,h,path); a rerun
replaces the index rows of the cameras it cuts. Default out: data/interim/track_crops (not in DVC yet; needs the videos).
The video is read once from the first to the last wanted frame of the window (seek is frame-accurate, checked).
Boxes are cut as int() and clipped to the image, as the ReID subset was; a box fully outside the image gives no crop.
"""
import argparse
import time

import cv2
import numpy as np
import pandas as pd

from src.common.config import ROOT, load_params
from src.common.video import iter_frames, video_path

K = 8                      # crops per track
MIN_W, MIN_H = 47, 35      # smallest crop in the ReID subset: prefer frames where the box is at least this big
OUT = ROOT / "data/interim/track_crops"
TRACKS = {                 # name -> CSV per camera; boxes in 4K px, 1-based frames (checked, see KAGGLE.md)
    "gt": ROOT / "outputs/tracks/gt/{cam}.csv",
    "botsort": ROOT.parent / "manual_tracking/runs/botsort_on_rfdetr_medium_1280/test/{cam}.csv",
}


def load_tracks(path, first, last) -> pd.DataFrame:
    """frame,track_id,x1,y1,x2,y2 inside the window; converts the contract's x,y,w,h."""
    df = pd.read_csv(path)
    if "w" in df:
        df = df.assign(x1=df.x, y1=df.y, x2=df.x + df.w, y2=df.y + df.h)
    return df.loc[df.frame.between(first, last), ["frame", "track_id", "x1", "y1", "x2", "y2"]]


def pick_frames(t: pd.DataFrame) -> pd.DataFrame:
    """K boxes of one track, spread evenly over its life; only big-enough boxes if the track has any.

    Cut the track into K equal pieces and take the middle of each: this skips the very first and last box,
    where the vehicle is usually entering or leaving the picture (cut off at the edge, blurred, occluded).
    """
    big = t[((t.x2 - t.x1) >= MIN_W) & ((t.y2 - t.y1) >= MIN_H)]
    t = (big if len(big) else t).sort_values("frame")
    idx = np.unique(((np.arange(K) + 0.5) / K * len(t)).astype(int))     # e.g. 80 boxes -> 5, 15, ..., 75
    return t.iloc[idx]


def cut_camera(cam: str, first: int, last: int, tracks: dict = TRACKS, out=OUT, raw_dir=ROOT / "data/raw/RoundaboutHD",
               limit_tracks: int | None = None) -> list[dict]:
    # 1. Which boxes to cut: K per track, for every set of tracks (optionally only the first N track ids per set).
    parts = []
    for name, path in tracks.items():
        t = load_tracks(str(path).format(cam=cam), first, last)
        if limit_tracks:
            t = t[t.track_id.isin(np.sort(t.track_id.unique())[:limit_tracks])]
        parts += [pick_frames(g).assign(tracks=name) for _, g in t.groupby("track_id")]
    wanted = pd.concat(parts)
    by_frame = dict(list(wanted.groupby("frame")))

    # 2. Read the window once, up to the last wanted frame, and cut the boxes of each wanted frame.
    rows = []
    for n, img in iter_frames(video_path(raw_dir, cam), first, int(wanted.frame.max())):
        if n not in by_frame:
            continue
        H, W = img.shape[:2]
        for b in by_frame[n].itertuples():
            x1, y1 = max(int(b.x1), 0), max(int(b.y1), 0)        # int() + clip to the image, as for the ReID subset
            x2, y2 = min(int(b.x2), W), min(int(b.y2), H)
            if x2 <= x1 or y2 <= y1:
                continue
            path = out / b.tracks / cam / f"{b.track_id}_{n:06d}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), img[y1:y2, x1:x2], [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append({"tracks": b.tracks, "cam": cam, "track_id": b.track_id, "frame": n,
                         "w": x2 - x1, "h": y2 - y1, "path": path.relative_to(ROOT).as_posix()})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cams", nargs="*", default=["cam01", "cam02", "cam03", "cam04"])
    ap.add_argument("--window", default="test", choices=["val", "test"])
    ap.add_argument("--unlock-test", action="store_true", help="required for the test window (only once, at the end)")
    ap.add_argument("--tracks-run", action="append", default=[],
                    help="outputs/tracks/<run>/ to cut (repeatable); default: the gt + BoT-SORT sets above")
    ap.add_argument("--raw-dir", default="data/raw/RoundaboutHD", help="folder with imagesc00N/video.mp4, repo-relative")
    ap.add_argument("--out", default="data/interim/track_crops", help="output folder, repo-relative")
    ap.add_argument("--limit-tracks", type=int, help="small check: only the first N track ids per set and camera")
    args = ap.parse_args()
    if args.window == "test" and not args.unlock_test:
        raise SystemExit("The test window is locked; pass --unlock-test only once every choice is final.")
    first, last = load_params()["det_split"]["windows"][args.window]
    tracks = {r: ROOT / f"outputs/tracks/{r}/{{cam}}.csv" for r in args.tracks_run} or TRACKS
    out, cams = ROOT / args.out, args.cams
    index = out / "index.csv"
    rows = [] if not index.exists() else pd.read_csv(index).query("cam not in @cams").to_dict("records")
    for cam in cams:
        t0 = time.time()
        rows += cut_camera(cam, first, last, tracks, out, ROOT / args.raw_dir, args.limit_tracks)
        print(f"{cam}: {sum(r['cam'] == cam for r in rows)} crops in {time.time() - t0:.0f} s")
    new = pd.DataFrame(rows).sort_values(["tracks", "cam", "track_id", "frame"])
    index.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(index, index=False, lineterminator="\n")
    print(new.groupby(["tracks", "cam"]).agg(tracks_n=("track_id", "nunique"), crops=("path", "size")))
