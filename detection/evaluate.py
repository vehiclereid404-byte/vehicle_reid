"""Grades the predictions of the run in settings.py: mAP@0.5 and mAP@0.5-0.95 (the COCO mAP@0.5:0.95), and
precision / recall / F1 / FP / FN at one confidence."""
import json

import cv2
import numpy as np
import pandas as pd
from settings import CONFIDENCE, DATASET, RUN

ROAD = json.loads((DATASET / "road_area" / "regions.json").read_text())   # road area polygons per camera


def load_labels(split):
    """The answer boxes of a split: one row per box, corners in 4K pixels, and moving or parked."""
    coco = json.loads((DATASET / "detection" / "annotations" / f"{split}.json").read_text())
    name_of = {im["id"]: im["file_name"] for im in coco["images"]}
    rows = []
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        rows.append({"image": name_of[a["image_id"]], "x1": x, "y1": y, "x2": x + w, "y2": y + h,
                     "state": a["state"]})
    return pd.DataFrame(rows)


def on_road(boxes):
    """True for boxes whose bottom-centre (where the car touches the ground) is inside the road area."""
    return np.array([any(cv2.pointPolygonTest(np.array(p, np.float32), ((b.x1 + b.x2) / 2, b.y2), False) >= 0
                         for p in ROAD[b.image[:5]]) for b in boxes.itertuples()], dtype=bool)


def best_overlap(guesses, labels):
    """For each guess, its largest overlap with a label box in the same picture (0 if there is none)."""
    boxes = {img: g[["x1", "y1", "x2", "y2"]].to_numpy() for img, g in labels.groupby("image")}
    return np.array([iou(np.array([g.x1, g.y1, g.x2, g.y2]), boxes[g.image]).max() if g.image in boxes else 0.0
                     for g in guesses.itertuples()])


def iou(box, boxes):
    """Overlap of one box with many boxes: shared area / combined area."""
    w = np.clip(np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0]), 0, None)
    h = np.clip(np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1]), 0, None)
    shared = w * h
    area_one = (box[2] - box[0]) * (box[3] - box[1])
    area_many = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return shared / (area_one + area_many - shared)


def match(guesses, labels, iou_threshold=0.5):
    """Goes through the guesses, most confident first, and marks each one a hit or a false alarm."""
    answers = {img: g[["x1", "y1", "x2", "y2"]].to_numpy() for img, g in labels.groupby("image")}
    found = {img: np.zeros(len(b), dtype=bool) for img, b in answers.items()}    # answer boxes already found
    guesses = guesses.sort_values("score", ascending=False)
    hit = []
    for g in guesses.itertuples():
        boxes = answers.get(g.image)
        is_hit = False
        if boxes is not None:
            overlaps = iou(np.array([g.x1, g.y1, g.x2, g.y2]), boxes)
            overlaps[found[g.image]] = 0          # an answer box can be matched only once
            best = overlaps.argmax()
            if overlaps[best] >= iou_threshold:
                found[g.image][best] = True
                is_hit = True
        hit.append(is_hit)
    return guesses.assign(hit=hit)


def evaluate(guesses, labels, iou_threshold=0.5, confidence=CONFIDENCE):
    # 1. mark each guess hit or false alarm
    guesses = match(guesses, labels, iou_threshold)
    hit = guesses.hit.to_numpy(dtype=bool)

    n_cars = len(labels)
    ap = average_precision(hit, n_cars)

    # 2. mAP@0.5:0.95 (COCO): the same AP at the overlaps 0.50, 0.55, ... 0.95, averaged. A loose box still counts at
    # 0.5 but not at 0.9, so this rewards tight boxes. (Written 0.5-0.95 in names: MLflow allows no ":" in a name.)
    strict = [average_precision(match(guesses, labels, t).hit.to_numpy(dtype=bool), n_cars)
              for t in np.arange(0.5, 0.951, 0.05)]

    # 3. precision and recall when you keep only guesses with score >= confidence
    keep = guesses.score.to_numpy() >= confidence
    n_hits = hit[keep].sum()
    prec = n_hits / max(keep.sum(), 1)
    rec = n_hits / n_cars
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    fp = int(keep.sum() - n_hits)                           # kept guesses that are on no car (false positives)
    fn = int(n_cars - n_hits)                               # cars that no kept guess is on (false negatives)

    return {"mAP@0.5": round(float(ap), 4), "mAP@0.5-0.95": round(float(np.mean(strict)), 4),
            "precision": round(float(prec), 4), "recall": round(float(rec), 4), "F1": round(float(f1), 4),
            "FP": fp, "FN": fn, "cars": n_cars, "guesses": len(guesses), "hits": int(n_hits)}


def average_precision(hit, n_cars):
    """AP = area under the precision-recall curve, measured the COCO way. hit: the guesses from most to least
    confident, True where the guess is on a car."""
    hits_so_far = np.cumsum(hit)
    precision = hits_so_far / np.arange(1, len(hit) + 1)    # precision and recall after each guess
    recall = hits_so_far / n_cars
    smooth = np.maximum.accumulate(precision[::-1])[::-1]   # precision may only go down as recall goes up
    at = np.searchsorted(recall, np.linspace(0, 1, 101))     # COCO: read the curve at recall 0, 0.01, ... 1.00
    return float(np.mean([smooth[i] if i < len(smooth) else 0.0 for i in at]))


def select_part(guesses, labels, is_target, iou_threshold=0.5):
    """The labels where is_target is True, and the guesses that are not on one of the other labels
    (a guess on, for example, a parked car is neither a hit nor a false alarm: it is left out)."""
    targets, others = labels[is_target], labels[~is_target]
    keep = (best_overlap(guesses, targets) >= iou_threshold) | (best_overlap(guesses, others) < iou_threshold)
    return guesses[keep], targets


def evaluate_part(guesses, labels, is_target, iou_threshold=0.5, **options):
    """Grades only the labels where is_target is True."""
    guesses, targets = select_part(guesses, labels, is_target, iou_threshold)
    return evaluate(guesses, targets, iou_threshold, **options)


def main():
    print("run:", RUN.name)
    for split in ["val", "train", "test"]:
        if not (RUN / "predictions" / f"{split}.csv").exists():
            continue
        guesses, labels = pd.read_csv(RUN / "predictions" / f"{split}.csv"), load_labels(split)
        moving_on_road = (labels.state != "parked") & on_road(labels)
        print(split, "all cars:            ", evaluate(guesses, labels))
        print(split, "moving cars on road: ", evaluate_part(guesses[on_road(guesses)], labels, moving_on_road))


if __name__ == "__main__":
    main()