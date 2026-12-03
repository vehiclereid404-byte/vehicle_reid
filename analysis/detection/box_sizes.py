"""How small the cars get when the 4K picture is shrunk: helps choose the detector's input size."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]        # the project folder
DATA = ROOT / "dataset"

# 1. one row per box, from all three splits
rows = []
for split in ["train", "val", "test"]:
    coco = json.loads((DATA / "detection" / "annotations" / f"{split}.json").read_text())
    cam_of = {im["id"]: im["cam"] for im in coco["images"]}
    class_of = {c["id"]: c["name"] for c in coco["categories"]}
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        rows.append({"split": split, "image_id": a["image_id"], "cam": cam_of[a["image_id"]],
                     "w": w, "h": h, "state": a["state"], "cls": class_of[a["category_id"]]})
boxes = pd.DataFrame(rows)
boxes["side"] = np.minimum(boxes.w, boxes.h)          # smaller side of the box, in pixels
boxes["moving"] = boxes.state != "parked"
train = boxes[boxes.split == "train"]

# 2. box sizes, moving vs parked
print("Smaller side of the boxes (px), train:")
print(train.groupby("moving").side.describe(percentiles=[0.1, 0.5, 0.9]).round(0), "\n")

# 3. what shrinking the 3840-wide frame does to the moving boxes
moving = train[train.moving]
print("Input width | median smaller side | share under 10 px  (moving boxes)")
for width in [640, 960, 1280, 1920, 3840]:
    side = moving.side * width / 3840
    print(f"{width:>11} | {side.median():>19.1f} | {(side < 10).mean():>17.0%}")
print()

# 4. per camera
print("Median smaller side per camera (px), moving boxes:")
print(moving.groupby("cam").side.median().round(0), "\n")

# 5. boxes per image
per_image = train.groupby("image_id").size()
print(f"Boxes per image: median {per_image.median():.0f}, max {per_image.max()}\n")

# 6. classes
print("Classes in train:")
print(train.cls.value_counts())

# 7. histogram (log scale, because sizes range from a few px to hundreds)
bins = np.logspace(np.log10(3), np.log10(1000), 50)
plt.hist(train[train.moving].side, bins=bins, alpha=0.6, label="moving")
plt.hist(train[~train.moving].side, bins=bins, alpha=0.6, label="parked")
for width, colour in [(640, "red"), (1280, "orange"), (1920, "green")]:
    plt.axvline(10 * 3840 / width, color=colour, linestyle="--",
                label=f"10 px after shrinking to {width}")
plt.xscale("log")
plt.xlabel("smaller side of box in the 4K frame (px)")
plt.ylabel("boxes")
plt.legend()
plt.title("Box sizes in train")
plt.show()
