"""Check detector predictions on sampled frames (e.g. Abhi's YOLOv9 val.csv) against a tracking run of the contract.

    python -m src.tracking.check_sampled_detections \
        --src data/external/abhi_yolov9_2026-12-07/yolov9c_1280_val/val.csv \
        --tracks bytetrack_on_rfdetr_medium_1280_val --window val

Source format: image,x1,y1,x2,y2,score with image = <cam>_<frame:06d>.jpg (full-frame 4K pixels).
This is an integration check, not a detector score and not a tracking input:
- the source has no track ids and covers only sampled frames (every 10th frame), so it cannot feed ReID or matching;
- frames that are not in the source are NOT treated as frames without vehicles, and nothing is interpolated;
- the score is the detector confidence; boxes below --min-score are kept in the format checks and only left out of
  the agreement check (the detection branch keeps boxes with score >= 0.5, detection/settings.py CONFIDENCE).

Reports per camera: format checks (columns, frame parsing, frames inside the window, the frame step, duplicates,
finite boxes, positive sizes, boxes inside the image) and agreement with the tracking run on the sampled frames
(one-to-one IoU >= 0.5 pairs; also at frame offsets -2..+2: the offset with the best mean IoU of the pairs shows
whether both use the same frame numbering).
Writes reports/metrics/<name>.json. The test window is refused.
"""
import argparse
import json
import re

import numpy as np
import pandas as pd

from src.common.config import ROOT, load_params
from src.common.io import TRACK_COLS, read_table
from src.evaluation.mtmc_eval import min_cost_assignment   # the tested exact assignment only, not the scorer

CAMS = ["cam01", "cam02", "cam03", "cam04"]
SRC_COLS = ["image", "x1", "y1", "x2", "y2", "score"]
IMAGE_W, IMAGE_H = 3840, 2160
NAME = re.compile(r"^(cam0[1-4])_(\d{6})\.jpg$")


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of every box in a (n,4 x1y1x2y2) with every box in b (m,4)."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)


def pairs(a: np.ndarray, b: np.ndarray, thr: float = 0.5) -> np.ndarray:
    """IoUs of the one-to-one pairs with IoU >= thr (Hungarian on IoU)."""
    if len(a) == 0 or len(b) == 0:
        return np.empty(0)
    m = iou_matrix(a, b)
    rc = min_cost_assignment(-m)
    v = np.array([m[r, c] for r, c in rc])
    return v[v >= thr]


def parse(df: pd.DataFrame) -> pd.DataFrame:
    p = df.image.str.extract(NAME)
    return df.assign(cam=p[0], frame=pd.to_numeric(p[1], errors="coerce"))


def check(src_path, tracks_run: str, window: str, min_score: float) -> dict:
    if window == "test":
        raise SystemExit("The test window stays locked.")
    first, last = load_params()["det_split"]["windows"][window]
    df = pd.read_csv(ROOT / src_path)
    rep = {"source": str(src_path), "tracks": tracks_run, "window": [first, last], "min_score": min_score,
           "columns_ok": list(df.columns) == SRC_COLS, "rows": len(df), "cams": {}}
    if not rep["columns_ok"]:
        return rep
    df = parse(df)
    rep["unparsed_image_names"] = int(df.cam.isna().sum() + df.frame.isna().sum())
    box = df[["x1", "y1", "x2", "y2"]].to_numpy(float)
    for cam in CAMS:
        d = df[df.cam == cam]
        b = d[["x1", "y1", "x2", "y2"]].to_numpy(float)
        frames = np.sort(d.frame.unique().astype(int))
        steps = np.unique(np.diff(frames)).tolist()
        s = {"rows": len(d), "frames": len(frames), "frame_min": int(frames.min()), "frame_max": int(frames.max()),
             "frame_steps": steps, "frames_outside_window": int((~pd.Series(frames).between(first, last)).sum()),
             "duplicate_rows": int(d.duplicated(["frame", "x1", "y1", "x2", "y2"]).sum()),
             "non_finite": int((~np.isfinite(b)).any(axis=1).sum()),
             "w_or_h_not_positive": int(((b[:, 2] <= b[:, 0]) | (b[:, 3] <= b[:, 1])).sum()),
             "outside_image": int(((b[:, 0] < 0) | (b[:, 1] < 0) | (b[:, 2] > IMAGE_W) | (b[:, 3] > IMAGE_H)).sum()),
             "score_range": [float(d.score.min()), float(d.score.max())],
             "rows_score_ge_min": int((d.score >= min_score).sum())}
        # agreement with the tracking run, on the sampled frames only
        t = read_table(ROOT / f"outputs/tracks/{tracks_run}/{cam}.csv", TRACK_COLS)
        t = t.assign(x2=t.x + t.w, y2=t.y + t.h)
        tb = {f: g[["x", "y", "x2", "y2"]].to_numpy(float) for f, g in t.groupby("frame")}
        db = {f: g[["x1", "y1", "x2", "y2"]].to_numpy(float) for f, g in d[d.score >= min_score].groupby("frame")}
        by_offset = {}
        for off in [-2, -1, 0, 1, 2]:
            ious, n_det, n_trk = [], 0, 0
            for f in frames:
                a, bb = db.get(f, np.empty((0, 4))), tb.get(f + off, np.empty((0, 4)))
                n_det += len(a); n_trk += len(bb)
                ious.append(pairs(a, bb))
            v = np.concatenate(ious)
            by_offset[off] = {"pairs": len(v), "det_boxes": n_det, "track_boxes": n_trk,
                              "share_of_track_boxes": round(len(v) / max(n_trk, 1), 4),
                              "share_of_det_boxes": round(len(v) / max(n_det, 1), 4),
                              "median_iou": round(float(np.median(v)), 4) if len(v) else None,
                              "mean_iou": round(float(np.mean(v)), 4) if len(v) else None}
        s["agreement_by_frame_offset"] = by_offset
        # vehicles move little between frames, so the pair count barely changes with the offset: the box fit does
        s["best_offset"] = max(by_offset, key=lambda o: by_offset[o]["mean_iou"] or 0)
        rep["cams"][cam] = s
    rep["all_box_values_finite"] = bool(np.isfinite(box).all())
    rep["format_ok"] = bool(rep["unparsed_image_names"] == 0 and all(
        c["frames_outside_window"] == 0 and c["duplicate_rows"] == 0 and c["non_finite"] == 0
        and c["w_or_h_not_positive"] == 0 and c["outside_image"] == 0 for c in rep["cams"].values()))
    rep["same_frame_numbering"] = all(c["best_offset"] == 0 for c in rep["cams"].values())
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="image,x1,y1,x2,y2,score CSV, repo-relative")
    ap.add_argument("--tracks", required=True, help="outputs/tracks/<run>/ to compare with")
    ap.add_argument("--window", default="val", choices=["val"])
    ap.add_argument("--min-score", type=float, default=0.5)
    ap.add_argument("--name", default="sampled_detections_check_yolov9c_1280_val")
    a = ap.parse_args()
    r = check(a.src, a.tracks, a.window, a.min_score)
    out = ROOT / "reports/metrics" / f"{a.name}.json"
    out.write_text(json.dumps(r, indent=1) + "\n")
    for cam, s in r["cams"].items():
        o = s["agreement_by_frame_offset"]
        print(cam, {k: s[k] for k in ["rows", "frames", "frame_min", "frame_max", "frame_steps", "duplicate_rows",
                                      "outside_image", "rows_score_ge_min", "best_offset"]},
              "offset 0:", o[0], "| mean IoU by offset:", {k: v["mean_iou"] for k, v in o.items()})
    print("format_ok", r["format_ok"], "same_frame_numbering", r["same_frame_numbering"], "->", out.relative_to(ROOT))
