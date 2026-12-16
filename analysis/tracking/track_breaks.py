"""Finds where the tracker loses a car and gives it a new ID (a "break"), and why. For example
    python analysis/tracking/track_breaks.py val
For every camera:
  1. gives each tracker ID the labelled car it covers most (boxes paired one-to-one per frame, overlap >= 0.5)
  2. a break = one labelled car covered by two tracker IDs one after the other (A ends, B starts later)
  3. per break: how long the gap is, how far the car jumped, and whether the detector still had a box
     on the car during the gap (no box: the car was hidden or missed; box: the tracker failed to match it)
  4. whether tracking/stitch.py joins A and B again, and how many of its joins are wrong (two different cars)
Writes work/track_breaks/<split>/<cam>.csv (one row per break) and <cam>.jpg (where the breaks are)."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]          # the project folder
sys.path.insert(0, str(ROOT / "tracking"))
from settings import BOXES, CAMS, DATASET, RUN, SPLITS   # noqa: E402  (tracking/settings.py)
import stitch                                             # noqa: E402  (tracking/stitch.py)

OUT = ROOT / "work" / "track_breaks"
MIN_OVERLAP = 0.5
BOX = ["x1", "y1", "x2", "y2"]


def overlaps(a, b):
    """Overlap (shared area / combined area) of every box in a with every box in b."""
    w = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    h = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return w * h / (area_a[:, None] + area_b[None, :] - w * h)


def load_truth(cam, split):
    """Labelled cars of one camera in one split: frame, car, x1, y1, x2, y2."""
    first, last = SPLITS.loc[split]
    t = pd.read_csv(DATASET / "tracking" / f"{cam}.csv")
    t = t[(t.frame >= first) & (t.frame <= last)]
    return pd.DataFrame({"frame": t.frame, "car": t.track_id, "x1": t.x, "y1": t.y, "x2": t.x + t.w, "y2": t.y + t.h})


def car_of_each_track(truth, tracks):
    """track_id -> the labelled car it covers in most frames (pairs per frame, largest total overlap)."""
    pairs = []
    tracks_by_frame = dict(tuple(tracks.groupby("frame")))
    for frame, t in truth.groupby("frame"):
        h = tracks_by_frame.get(frame)
        if h is None:
            continue
        o = overlaps(t[BOX].to_numpy(), h[BOX].to_numpy())
        for r, c in zip(*linear_sum_assignment(-o)):
            if o[r, c] >= MIN_OVERLAP:
                pairs.append((h.track_id.iloc[c], t.car.iloc[r]))
    pairs = pd.DataFrame(pairs, columns=["track_id", "car"])
    return pairs.groupby("track_id").car.agg(lambda c: c.mode().iloc[0])


def detector_saw_car(truth, boxes, car, first, last):
    """Share of the frames first..last in which the detector has a box on the labelled car (overlap >= 0.5)."""
    t = truth[(truth.car == car) & truth.frame.between(first, last)]
    if t.empty:
        return np.nan                    # no frames in between (B starts right after A), or no label there
    b = boxes[boxes.frame.between(first, last)]
    b_by_frame = {f: g[BOX].to_numpy() for f, g in b.groupby("frame")}
    seen = [f in b_by_frame and overlaps(r[BOX].to_numpy(float)[None], b_by_frame[f]).max() >= MIN_OVERLAP
            for f, r in t.set_index("frame").iterrows()]
    return float(np.mean(seen))


def find_breaks(truth, tracks, boxes):
    """One row per break: car, track A (ends) and track B (starts later), gap, jump, detector, stitched."""
    car_of = car_of_each_track(truth, tracks)
    ends = stitch.track_ends(tracks)                      # start/end frame and point of every track
    ends = ends.join(car_of.rename("car"), how="inner")
    root = stitch.relabel(tracks, stitch.choose_links(stitch.find_links(stitch.track_ends(tracks))))
    root = root.groupby(tracks.track_id).track_id.first()     # old track_id -> id after stitching
    rows = []
    for car, e in ends.sort_values("start_frame").groupby("car"):
        for (a, ea), (b, eb) in zip(e.iloc[:-1].iterrows(), e.iloc[1:].iterrows()):
            gap = eb.start_frame - ea.end_frame
            if gap <= 0:                                  # A and B overlap in time: not a break
                continue
            jump = np.hypot(eb.start_x - ea.end_x, eb.start_y - ea.end_y)
            rows.append({
                "car": car, "track_a": a, "track_b": b, "end_frame_a": ea.end_frame, "gap_frames": gap,
                "end_x": round(ea.end_x), "end_y": round(ea.end_y),
                "start_x": round(eb.start_x), "start_y": round(eb.start_y),
                "jump_px": round(jump), "jump_widths": round(jump / ea.width, 2),
                "detector_saw_car": detector_saw_car(truth, boxes, car, ea.end_frame + 1, eb.start_frame - 1),
                "stitched": root[a] == root[b],
            })
    return pd.DataFrame(rows)


def check_joins(truth, tracks):
    """stitch.py's joins: how many there are, how many join two tracks that both cover a labelled car,
    and how many of those join two different cars (wrong). Joins of unlabelled tracks (parked cars,
    traffic outside the labelled area) can't be checked."""
    car_of = car_of_each_track(truth, tracks)
    predecessor = stitch.choose_links(stitch.find_links(stitch.track_ends(tracks)))
    known = [(a, b) for b, a in predecessor.items() if a in car_of and b in car_of]
    return len(predecessor), len(known), sum(car_of[a] != car_of[b] for a, b in known)


def first_frame(cam):
    """The first video frame, from videos/<cam>.mp4 (Udhay's layout) or data/raw/RoundaboutHD (the dataset zip)."""
    for path in [ROOT / "videos" / f"{cam}.mp4",
                 ROOT / "data" / "raw" / "RoundaboutHD" / f"imagesc00{cam[-1]}" / "video.mp4"]:
        if path.exists():
            ok, img = cv2.VideoCapture(str(path)).read()
            if ok:
                return img
    return np.full((2160, 3840, 3), 60, np.uint8)        # no video: grey background


def draw(cam, breaks, path):
    """Red = a track ends, green = the same car's next track starts; white line = stitch.py joins them,
    yellow line = it does not."""
    img = first_frame(cam)
    for b in breaks.itertuples():
        a, s = (int(b.end_x), int(b.end_y)), (int(b.start_x), int(b.start_y))
        cv2.line(img, a, s, (255, 255, 255) if b.stitched else (0, 220, 255), 4)
        cv2.circle(img, a, 14, (0, 0, 255), -1)
        cv2.circle(img, s, 14, (0, 200, 0), -1)
    cv2.imwrite(str(path), cv2.resize(img, (1920, 1080)), [cv2.IMWRITE_JPEG_QUALITY, 88])


def main():
    for split in sys.argv[1:] or ["val"]:
        (OUT / split).mkdir(parents=True, exist_ok=True)
        summary = {}
        for cam in CAMS:
            truth = load_truth(cam, split)
            tracks = pd.read_csv(RUN / split / f"{cam}.csv")
            boxes = pd.read_csv(ROOT / "runs" / BOXES / "every_frame" / split / f"{cam}.csv")
            breaks = find_breaks(truth, tracks, boxes)
            breaks.to_csv(OUT / split / f"{cam}.csv", index=False)
            draw(cam, breaks, OUT / split / f"{cam}.jpg")
            joins, checked, wrong = check_joins(truth, tracks)
            hidden = breaks.detector_saw_car < 0.5            # detector had no box on the car most of the gap
            summary[cam] = {
                "cars": truth.car.nunique(),
                "breaks": len(breaks),
                "median gap (frames)": breaks.gap_frames.median(),
                "median jump (px)": breaks.jump_px.median(),
                "median jump (box widths)": breaks.jump_widths.median(),
                "car hidden/missed in gap": int(hidden.sum()),
                "breaks stitched": int(breaks.stitched.sum()),
                "stitch joins": joins,
                "joins on labelled cars": checked,
                "wrong joins": wrong,
            }
        print(f"\n{split}, run {RUN.name}")
        print(pd.DataFrame.from_dict(summary, orient="index").to_string())
        print(f"\nper-break tables and pictures: {OUT / split}")


if __name__ == "__main__":
    main()
