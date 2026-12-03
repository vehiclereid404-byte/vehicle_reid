"""Draws the labels and the road area on one frame of each camera, and checks YOLO and COCO labels agree."""
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]        # the project folder
DATA = ROOT / "dataset"
SPLIT = "val"
FRAME = 501
CAMS = ["cam01", "cam02", "cam03", "cam04"]
OUT = ROOT / "work" / "look_at_data"               # the pictures this script draws
OUT.mkdir(parents=True, exist_ok=True)

# OpenCV colours are BGR, not RGB
STATE_COLOUR = {"moving_sct": (0, 200, 0),      # green: moving, tracked
                "moving_bg": (255, 128, 0),     # blue: other moving traffic
                "parked": (160, 160, 160)}      # grey: parked
YOLO_COLOUR = (0, 0, 255)                       # red, thin, drawn on top
ROAD_COLOUR = (0, 255, 255)                     # yellow


def read_yolo_boxes(label_path, img_w, img_h):
    """YOLO lines 'class cx cy w h' (fractions 0-1) -> (class, x1, y1, x2, y2) in pixels."""
    boxes = []
    for line in label_path.read_text().splitlines():
        if not line.strip():
            continue
        cls, cx, cy, w, h = line.split()
        cx, cy = float(cx) * img_w, float(cy) * img_h
        w, h = float(w) * img_w, float(h) * img_h
        boxes.append((int(cls), cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    return boxes


def read_coco_boxes(coco, file_name):
    """COCO boxes [x, y, w, h] (top-left corner, pixels) of one image -> (state, x1, y1, x2, y2)."""
    image_id = next(im["id"] for im in coco["images"] if im["file_name"] == file_name)
    boxes = []
    for a in coco["annotations"]:
        if a["image_id"] == image_id:
            x, y, w, h = a["bbox"]
            boxes.append((a["state"], x, y, x + w, y + h))
    return boxes


coco = json.loads((DATA / "detection" / "annotations" / f"{SPLIT}.json").read_text())
regions = json.loads((DATA / "road_area" / "regions.json").read_text())

for cam in CAMS:
    name = f"{cam}_{FRAME:06d}"
    img = cv2.imread(str(DATA / "detection" / "images" / SPLIT / f"{name}.jpg"))
    img_h, img_w = img.shape[:2]

    # 1. road area
    for polygon in regions[cam]:
        pts = np.array(polygon, dtype=np.int32)
        cv2.polylines(img, [pts], isClosed=True, color=ROAD_COLOUR, thickness=4)

    # 2. COCO boxes, thick, coloured by state
    coco_boxes = read_coco_boxes(coco, f"{name}.jpg")
    for state, x1, y1, x2, y2 in coco_boxes:
        cv2.rectangle(img, (round(x1), round(y1)), (round(x2), round(y2)), STATE_COLOUR[state], 6)

    # 3. YOLO boxes, thin red, on top: they should sit exactly on the COCO boxes
    yolo_boxes = read_yolo_boxes(DATA / "detection" / "labels" / SPLIT / f"{name}.txt", img_w, img_h)
    for cls, x1, y1, x2, y2 in yolo_boxes:
        cv2.rectangle(img, (round(x1), round(y1)), (round(x2), round(y2)), YOLO_COLOUR, 2)

    # 4. checks and numbers
    # for each YOLO box, the closest COCO box; worst corner difference in pixels (should be ~0)
    worst = max(min(max(abs(a - b) for a, b in zip(yb[1:], cb[1:])) for cb in coco_boxes)
                for yb in yolo_boxes)
    heights = sorted(round(b[4] - b[2]) for b in coco_boxes)
    print(f"{name}: image {img.shape}, YOLO boxes {len(yolo_boxes)}, COCO boxes {len(coco_boxes)}, "
          f"worst YOLO-COCO difference {worst:.2f} px")
    print(f"   states {dict(Counter(b[0] for b in coco_boxes))}")
    print(f"   box heights (px): smallest {heights[0]}, median {heights[len(heights) // 2]}, largest {heights[-1]}")

    # 5. save: full 4K for zooming in, and a 1920-wide copy for a quick look
    cv2.imwrite(str(OUT / f"{name}_full.jpg"), img)
    cv2.imwrite(str(OUT / f"{name}.jpg"), cv2.resize(img, (1920, 1080), interpolation=cv2.INTER_AREA))

print("pictures saved in", OUT.resolve())
