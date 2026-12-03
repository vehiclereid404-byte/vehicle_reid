"""Looks at the mistakes of the run in detection/settings.py on the val pictures:
which cars are missed, and what the false alarms are. Pictures go to work/mistakes/."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent     # the project folder
sys.path.insert(0, str(ROOT / "detection"))       # to use the detection code
from evaluate import ROAD, iou, on_road           # noqa: E402  the same rules as the grading
from settings import DATASET, RUN                 # noqa: E402

CONFIDENCE = 0.5                                  # boxes below this don't count (as in evaluate.py)
OUT = ROOT / "work" / "mistakes"
SIZE_EDGES = [0, 32, 64, 128, 100_000]            # smaller side of a box, in 4K pixels
SIZE_NAMES = ["under 32", "32-64", "64-128", "128+"]


def load_labels(split):
    """Label boxes with their camera and state (moving or parked), corners in 4K pixels."""
    coco = json.loads((DATASET / "detection" / "annotations" / f"{split}.json").read_text())
    images = {im["id"]: im for im in coco["images"]}
    rows = []
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        im = images[a["image_id"]]
        rows.append({"image": im["file_name"], "cam": im["cam"], "state": a["state"],
                     "x1": x, "y1": y, "x2": x + w, "y2": y + h})
    return pd.DataFrame(rows)


def describe(boxes):
    """Adds size group and 'on the road' (bottom-centre inside the camera's road area)."""
    side = np.minimum(boxes.x2 - boxes.x1, boxes.y2 - boxes.y1)
    boxes["size"] = pd.cut(side, SIZE_EDGES, labels=SIZE_NAMES, right=False)
    boxes["on_road"] = on_road(boxes)
    return boxes


def match(guesses, labels):
    """Marks each label found or missed, and each guess hit or false alarm (most confident guesses first)."""
    labels["found"] = False
    guesses = guesses[guesses.score >= CONFIDENCE].sort_values("score", ascending=False).copy()
    guesses["hit"] = False
    guesses["best_overlap"] = 0.0                 # best overlap with any label, to tell "wrong place" from "nothing"
    by_image = {img: g.index.to_numpy() for img, g in labels.groupby("image")}
    for i, g in guesses.iterrows():
        idx = by_image.get(g.image)
        if idx is None:
            continue
        overlaps = iou(np.array([g.x1, g.y1, g.x2, g.y2]), labels.loc[idx, ["x1", "y1", "x2", "y2"]].to_numpy())
        guesses.at[i, "best_overlap"] = overlaps.max()
        overlaps[labels.loc[idx, "found"].to_numpy()] = 0
        best = overlaps.argmax()
        if overlaps[best] >= 0.5:
            labels.at[idx[best], "found"] = True
            guesses.at[i, "hit"] = True
    return guesses, labels


def found_table(labels, by):
    t = labels.groupby(by, observed=True).found.agg(cars="size", found="sum")
    t["missed"] = t.cars - t.found
    t["found %"] = (100 * t.found / t.cars).round(1)
    return t


def tile(img, b, text, size=(200, 150)):
    """A crop around one box, with the box drawn and a caption, fitted into a fixed-size tile."""
    m = max(30, int(0.6 * max(b.x2 - b.x1, b.y2 - b.y1)))
    x0, y0 = max(0, int(b.x1) - m), max(0, int(b.y1) - m)
    crop = img[y0:int(b.y2) + m, x0:int(b.x2) + m].copy()
    cv2.rectangle(crop, (int(b.x1) - x0, int(b.y1) - y0), (int(b.x2) - x0, int(b.y2) - y0), (0, 0, 255), 2)
    scale = min(size[0] / crop.shape[1], (size[1] - 20) / crop.shape[0])
    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))))
    out = np.full((size[1], size[0], 3), 255, np.uint8)
    out[20:20 + crop.shape[0], :crop.shape[1]] = crop
    cv2.putText(out, text, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def grid(boxes, caption, name, columns=8, count=40):
    """Saves up to `count` tiles, one per box, in a grid."""
    tiles, cache = [], {}
    for b in boxes.head(count).itertuples():
        if b.image not in cache:
            cache[b.image] = cv2.imread(str(DATASET / "detection" / "images" / "val" / b.image))
        tiles.append(tile(cache[b.image], b, caption(b)))
    if not tiles:
        return
    tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % columns)
    rows = [np.hstack(tiles[i:i + columns]) for i in range(0, len(tiles), columns)]
    cv2.imwrite(str(OUT / name), np.vstack(rows))


def frame(image, labels, guesses):
    """One val picture: road area yellow, found cars green, missed cars red, false alarms orange."""
    img = cv2.imread(str(DATASET / "detection" / "images" / "val" / image))
    for p in ROAD[image[:5]]:
        cv2.polylines(img, [np.array(p, np.int32)], True, (0, 255, 255), 3)
    for b in labels[labels.image == image].itertuples():
        cv2.rectangle(img, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), (0, 200, 0) if b.found else (0, 0, 255), 4)
    for b in guesses[(guesses.image == image) & ~guesses.hit].itertuples():
        cv2.rectangle(img, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), (0, 140, 255), 4)
    cv2.imwrite(str(OUT / f"frame_{image}"), cv2.resize(img, (1920, 1080), interpolation=cv2.INTER_AREA))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    labels = describe(load_labels("val"))
    guesses = pd.read_csv(RUN / "predictions" / "val.csv").assign(cam=lambda d: d.image.str[:5])
    guesses, labels = match(describe(guesses), labels)
    labels["moving"] = labels.state != "parked"

    print(f"run {RUN.name}, val, confidence >= {CONFIDENCE}")
    print(f"cars {len(labels)}, found {labels.found.sum()}, missed {(~labels.found).sum()}; "
          f"guesses {len(guesses)}, false alarms {(~guesses.hit).sum()}\n")
    print("MISSED CARS by state:\n", found_table(labels, "state"), "\n")
    print("by size (smaller side, 4K px):\n", found_table(labels, "size"), "\n")
    print("by camera:\n", found_table(labels, "cam"), "\n")
    print("moving cars, on the road or not:\n", found_table(labels[labels.moving], "on_road"), "\n")

    alarms = guesses[~guesses.hit].copy()
    alarms["kind"] = np.where(alarms.best_overlap >= 0.1, "near a labelled car", "no labelled car there")
    print("FALSE ALARMS by kind:\n", alarms.groupby(["kind", "on_road"]).size().unstack(fill_value=0), "\n")
    print("by camera:\n", alarms.groupby("cam").size().to_string(), "\n")

    # pictures: the mistakes that matter most first
    missed = labels[~labels.found & labels.moving & labels.on_road].sort_values("x2")
    grid(missed, lambda b: f"{b.cam} {b.image[6:12]} {int(min(b.x2 - b.x1, b.y2 - b.y1))}px", "missed_moving_on_road.jpg")
    grid(alarms[alarms.on_road], lambda b: f"{b.cam} {b.image[6:12]} score {b.score:.2f}", "false_alarms_on_road.jpg")
    grid(alarms[~alarms.on_road], lambda b: f"{b.cam} {b.image[6:12]} score {b.score:.2f}", "false_alarms_off_road.jpg")
    worst = labels[~labels.found & labels.moving].image.value_counts().index[:2]
    for image in worst:
        frame(image, labels, guesses)
    print("pictures in", OUT)


if __name__ == "__main__":
    main()
