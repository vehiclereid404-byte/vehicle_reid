"""Makes the crop training data for the ROI idea, next to work/data/train (which stays as it is):
    work/data/train_fixed/    the ROI windows of rois.py, moved and resized a little each time
    work/data/train_random/   random windows centred on the road, at random sizes
One crop of each kind per training picture, cut from the 4K original; labels moved into the crop (YOLO format)."""
import json
import random

import cv2
import numpy as np
from rois import WINDOWS
from settings import DATA, DATASET

SEED = 0
SHIFT = 0.1                   # fixed windows move by up to 10 % of their size ...
SCALE = (0.8, 1.25)           # ... and become 0.8x to 1.25x as big
RANDOM_WIDTH = (960, 1920)    # random windows: 960 to 1920 px wide in 4K (2x to 4x zoom), always 16:9
KEEP = 0.5                    # a car cut by the crop edge stays labelled (clipped) if at least half of it is inside
TRIES = 20                    # each crop is drawn up to this many times, keeping the one that cuts the fewest cars badly
W4K, H4K = 3840, 2160
ROAD = json.loads((DATASET / "road_area" / "regions.json").read_text())


def labels_of(stem):
    """All boxes of one 4K training picture, as corners in pixels (every box is a vehicle)."""
    rows = [line.split()[1:] for line in (DATASET / "detection" / "labels" / "train" / f"{stem}.txt")
            .read_text().splitlines() if line.strip()]
    cx, cy, w, h = np.array(rows, dtype=float).reshape(-1, 4).T
    return np.stack([(cx - w / 2) * W4K, (cy - h / 2) * H4K, (cx + w / 2) * W4K, (cy + h / 2) * H4K], axis=1)


def cut(boxes, window):
    """The boxes moved into the window (x, y, w, h), and how many cars it cuts badly: partly inside, but less
    than KEEP of them. Those can't be labelled well either way, so crops that cut few of them are preferred."""
    x, y, w, h = window
    inside = (np.clip(np.minimum(boxes[:, 2], x + w) - np.maximum(boxes[:, 0], x), 0, None)
              * np.clip(np.minimum(boxes[:, 3], y + h) - np.maximum(boxes[:, 1], y), 0, None))
    share = inside / ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    keep = share >= KEEP
    moved = np.stack([np.maximum(boxes[keep, 0], x) - x, np.maximum(boxes[keep, 1], y) - y,
                      np.minimum(boxes[keep, 2], x + w) - x, np.minimum(boxes[keep, 3], y + h) - y], axis=1)
    return moved, int(((share > 0) & ~keep).sum())


def inside_frame(cx, cy, w, h):
    """A window of size w x h centred near (cx, cy), pushed inside the 4K frame."""
    x = min(max(round(cx - w / 2), 0), W4K - w)
    y = min(max(round(cy - h / 2), 0), H4K - h)
    return x, y, w, h


def fixed_window(cam):
    """One of the camera's ROI windows, moved and resized a little."""
    x, y, w, h = random.choice(WINDOWS[cam])
    scale = random.uniform(*SCALE)
    return inside_frame(x + w / 2 + random.uniform(-SHIFT, SHIFT) * w, y + h / 2 + random.uniform(-SHIFT, SHIFT) * h,
                        round(w * scale), round(h * scale))


def random_window(cam):
    """A 16:9 window of random size, centred on a random point of the camera's road area."""
    polygons = [np.array(p, np.float32) for p in ROAD[cam]]
    polygon = random.choices(polygons, weights=[cv2.contourArea(p) for p in polygons])[0]   # big roads more often
    (left, top), (right, bottom) = polygon.min(axis=0), polygon.max(axis=0)
    while True:                                          # a random point inside the polygon
        px, py = random.uniform(left, right), random.uniform(top, bottom)
        if cv2.pointPolygonTest(polygon, (px, py), False) >= 0:
            break
    width = random.randint(*RANDOM_WIDTH)
    return inside_frame(px, py, width, round(width * 9 / 16))


def main():
    random.seed(SEED)
    kinds = {"train_fixed": fixed_window, "train_random": random_window}
    for kind in kinds:
        (DATA / kind / "images").mkdir(parents=True, exist_ok=True)
        (DATA / kind / "labels").mkdir(parents=True, exist_ok=True)
    pictures = sorted((DATASET / "detection" / "images" / "train").glob("*.jpg"))
    totals = {kind: {"crops": 0, "boxes": 0, "cut_badly": 0} for kind in kinds}
    for i, path in enumerate(pictures, start=1):
        image, boxes, cam = cv2.imread(str(path)), labels_of(path.stem), path.name[:5]
        for kind, draw in kinds.items():
            tries = [draw(cam) for _ in range(TRIES)]
            window = min(tries, key=lambda t: (len(cut(boxes, t)[0]) == 0, cut(boxes, t)[1]))   # has a car, fewest bad cuts
            moved, bad = cut(boxes, window)
            x, y, w, h = window
            cv2.imwrite(str(DATA / kind / "images" / path.name), image[y:y + h, x:x + w],
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            lines = [f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
                     for x1, y1, x2, y2 in moved]
            (DATA / kind / "labels" / f"{path.stem}.txt").write_text("\n".join(lines))
            totals[kind]["crops"] += 1
            totals[kind]["boxes"] += len(moved)
            totals[kind]["cut_badly"] += bad
        if i % 200 == 0:
            print(f"  {i} of {len(pictures)} pictures")
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
