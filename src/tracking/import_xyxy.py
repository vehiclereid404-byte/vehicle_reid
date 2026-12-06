"""Import tracker output given as frame,track_id,x1,y1,x2,y2 (e.g. the ByteTrack branch) into the contract format.

    python -m src.tracking.import_xyxy --src data/external/bytetrack_on_rfdetr_medium_1280/val \
        --run bytetrack_on_rfdetr_medium_1280_val --window val

Reads <src>/<cam>.csv for cam01..cam04 and writes outputs/tracks/<run>/<cam>.csv with the contract columns
frame,track_id,x,y,w,h,score,cls (docs/pipeline_contract.md, via src/common/io.py), plus
outputs/tracks/<run>/import_report.json. Nothing else changes: same rows, same order, same frame and track_id.

Conversion: x = x1, y = y1, w = x2 - x1, h = y2 - y1 (full-frame 4K pixels, 1-based frames, as the source).
The source has no score and no class:
- `score` is left EMPTY (NaN = unknown). It is not a confidence; nothing downstream of tracks reads it
  (crop cutting, embedding, matching, the parked rule and the masks use frame, track_id and the box only).
- `cls` = 2, the contract's "vehicle" label (SCT gt uses 2 for every vehicle; the RF-DETR model is single-class
  "vehicle"). It is a label, not a detector output.

Checks (all reported; nothing is dropped, clipped or renumbered):
- errors, nothing is written: a camera file missing, wrong columns, a non-integer frame or track_id, a duplicate
  (frame, track_id), a non-finite coordinate, or a box with w <= 0 or h <= 0;
- warnings, written unchanged and counted: frames outside the window, boxes reaching outside the image
  (IMAGE_W x IMAGE_H; the detector may predict slightly past the edge).
After writing, the file is read back and compared with the source (row count, track ids, frames, boxes).
One tracking run per window: the source tracker restarts its track ids per split, so val and test must not share a run.
"""
import argparse
import json

import numpy as np
import pandas as pd

from src.common.config import ROOT, load_params
from src.common.io import TRACK_COLS, read_table, write_table

CAMS = ["cam01", "cam02", "cam03", "cam04"]
SRC_COLS = ["frame", "track_id", "x1", "y1", "x2", "y2"]
IMAGE_W, IMAGE_H = 3840, 2160     # all 4 videos (contract); checked on the video when it is available


def convert(src: pd.DataFrame) -> pd.DataFrame:
    """frame,track_id,x1,y1,x2,y2 -> contract columns; score unknown (NaN), cls 2 (vehicle)."""
    return pd.DataFrame({"frame": src.frame, "track_id": src.track_id, "x": src.x1, "y": src.y1,
                         "w": src.x2 - src.x1, "h": src.y2 - src.y1, "score": np.nan, "cls": 2})


def check_source(df: pd.DataFrame, first: int, last: int) -> tuple[list[str], dict]:
    """(errors, stats) of one camera's source table."""
    errors, s = [], {}
    if list(df.columns) != SRC_COLS:
        return [f"columns {list(df.columns)} != {SRC_COLS}"], s
    for c in ["frame", "track_id"]:
        if not pd.api.types.is_integer_dtype(df[c]):
            errors.append(f"{c} is not integer ({df[c].dtype})")
    box = df[["x1", "y1", "x2", "y2"]].to_numpy(float)
    if not np.isfinite(box).all():
        errors.append(f"{int((~np.isfinite(box)).any(axis=1).sum())} rows with a non-finite coordinate")
    dup = int(df.duplicated(["frame", "track_id"]).sum())
    if dup:
        errors.append(f"{dup} duplicate (frame, track_id) rows")
    w, h = df.x2 - df.x1, df.y2 - df.y1
    if ((w <= 0) | (h <= 0)).any():
        errors.append(f"{int(((w <= 0) | (h <= 0)).sum())} boxes with w <= 0 or h <= 0")
    outside = (df.x1 < 0) | (df.y1 < 0) | (df.x2 > IMAGE_W) | (df.y2 > IMAGE_H)
    s.update(rows=len(df), tracks=int(df.track_id.nunique()), frame_min=int(df.frame.min()),
             frame_max=int(df.frame.max()), frames_with_boxes=int(df.frame.nunique()),
             rows_outside_window=int((~df.frame.between(first, last)).sum()),
             rows_box_outside_image=int(outside.sum()),
             max_px_outside_image=float(np.max([0, -df.x1.min(), -df.y1.min(), df.x2.max() - IMAGE_W,
                                                df.y2.max() - IMAGE_H])),
             x_range=[float(df.x1.min()), float(df.x2.max())], y_range=[float(df.y1.min()), float(df.y2.max())],
             box_w_px=[float(w.min()), float(np.median(w)), float(w.max())],
             box_h_px=[float(h.min()), float(np.median(h)), float(h.max())],
             track_len_frames=[int(v) for v in np.percentile(df.groupby("track_id").size(), [0, 50, 100])])
    return errors, s


def round_trip_ok(src: pd.DataFrame, path) -> bool:
    back = read_table(path, TRACK_COLS)
    return (len(back) == len(src) and (back.frame.to_numpy() == src.frame.to_numpy()).all()
            and (back.track_id.to_numpy() == src.track_id.to_numpy()).all()
            and np.allclose(back.x, src.x1, rtol=0, atol=1e-6) and np.allclose(back.y, src.y1, rtol=0, atol=1e-6)
            and np.allclose(back.x + back.w, src.x2, rtol=0, atol=1e-6)
            and np.allclose(back.y + back.h, src.y2, rtol=0, atol=1e-6)
            and back.score.isna().all() and (back.cls == 2).all())


def main(src_dir, run: str, window: str) -> dict:
    if window == "test":
        raise SystemExit("Only the val window is imported for now; the test window stays locked.")
    first, last = load_params()["det_split"]["windows"][window]
    src_dir = ROOT / src_dir
    out = ROOT / "outputs/tracks" / run
    if out.exists():
        raise SystemExit(f"{out.relative_to(ROOT)} exists; choose a new run name (existing results are not overwritten).")
    sources, report, errors = {}, {"source": str(src_dir.relative_to(ROOT)), "run": run, "window": [first, last],
                                   "conversion": "x=x1, y=y1, w=x2-x1, h=y2-y1; score empty (unknown); cls 2 (vehicle label)",
                                   "image_size": [IMAGE_W, IMAGE_H], "cams": {}}, {}
    for cam in CAMS:
        p = src_dir / f"{cam}.csv"
        if not p.exists():
            errors[cam] = ["file missing"]
            continue
        sources[cam] = pd.read_csv(p)
        e, s = check_source(sources[cam], first, last)
        report["cams"][cam] = s
        if e:
            errors[cam] = e
    if errors:
        raise SystemExit(f"Not imported, errors: {errors}")
    for cam, src in sources.items():
        write_table(convert(src), out / f"{cam}.csv", TRACK_COLS)
        report["cams"][cam]["round_trip_ok"] = bool(round_trip_ok(src, out / f"{cam}.csv"))
    report["all_round_trips_ok"] = all(c["round_trip_ok"] for c in report["cams"].values())
    (out / "import_report.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="folder with cam01..cam04.csv (frame,track_id,x1,y1,x2,y2), repo-relative")
    ap.add_argument("--run", required=True, help="outputs/tracks/<run>/")
    ap.add_argument("--window", default="val", choices=["val"])
    a = ap.parse_args()
    r = main(a.src, a.run, a.window)
    for cam, s in r["cams"].items():
        print(cam, {k: s[k] for k in ["rows", "tracks", "frame_min", "frame_max", "rows_outside_window",
                                      "rows_box_outside_image", "max_px_outside_image", "round_trip_ok"]})
    print("written:", f"outputs/tracks/{r['run']}/")
