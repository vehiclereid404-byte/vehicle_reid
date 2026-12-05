"""Looks at the ReID photos: how many photos each car has, how many cameras see it, how big the photos are,
whether every query can be found, and what a car looks like on each camera."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]          # the project folder
REID = ROOT / "dataset" / "reid"
CAMS = ["cam01", "cam02", "cam03", "cam04"]
OUT = ROOT / "work" / "look_at_reid"                # the picture this script draws
OUT.mkdir(parents=True, exist_ok=True)
CARS_TO_SHOW = 6
TILE = (256, 128)                                   # width, height of one photo in the picture


def tile(file, text):
    """The photo, scaled to fit TILE without stretching, on grey, with a label."""
    img = cv2.imread(str(REID / file))
    scale = min(TILE[0] / img.shape[1], TILE[1] / img.shape[0])
    img = cv2.resize(img, None, fx=scale, fy=scale)
    out = np.full((TILE[1], TILE[0], 3), 128, np.uint8)
    out[:img.shape[0], :img.shape[1]] = img
    cv2.putText(out, text, (4, TILE[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return out


photos = pd.read_csv(REID / "crops.csv")            # file, split, role, vehicle_id, cam, frame, track_id, w, h
train = photos[photos.split == "train"]

# 1. how many photos each training car has
per_car = train.groupby("vehicle_id").size()
print(f"1. photos per training car: smallest {per_car.min()}, median {per_car.median():.0f}, largest {per_car.max()}; "
      f"cars with fewer than 4: {(per_car < 4).sum()} of {len(per_car)}")

# 2. how many cameras see each car, per split
cams_per_car = photos.groupby(["split", "vehicle_id"]).cam.nunique()
print("\n2. cars seen by 1, 2, 3, 4 cameras")
print(cams_per_car.groupby("split").value_counts().unstack(fill_value=0).to_string())

# 3. photo sizes, per camera
print("\n3. photos and their median size (px), per camera")
print(photos.groupby("cam").agg(photos=("file", "size"), width=("w", "median"), height=("h", "median")).to_string())
print(f"wider than tall: {100 * (photos.w > photos.h).mean():.0f}%, "
      f"smaller than {TILE[0]}x{TILE[1]} on both sides (will be enlarged): "
      f"{100 * ((photos.w < TILE[0]) & (photos.h < TILE[1])).mean():.0f}%")

# 4. can every query be found? It needs a gallery photo of the same car on another camera
print("\n4. right answers in the gallery for each query (same car, another camera)")
for split in ["val", "test"]:
    query = photos[(photos.split == split) & (photos.role == "query")]
    gallery = photos[(photos.split == split) & (photos.role == "gallery")]
    pairs = query.merge(gallery, on="vehicle_id", suffixes=("", "_g"))
    right = pairs[pairs.cam != pairs.cam_g].groupby("file").size().reindex(query.file, fill_value=0)
    print(f"{split}: {len(query)} queries, gallery {len(gallery)} photos; right answers per query: "
          f"smallest {right.min()}, median {right.median():.0f}; queries with none: {(right == 0).sum()}")

# 5. picture: training cars seen by all 4 cameras, one row each, the middle photo of each camera
on_all = cams_per_car["train"][cams_per_car["train"] == len(CAMS)].index[:CARS_TO_SHOW]
rows = []
for car in on_all:
    photos_of_car = train[train.vehicle_id == car].sort_values("frame")
    middle = {cam: g.file.iloc[len(g) // 2] for cam, g in photos_of_car.groupby("cam")}
    rows.append(np.hstack([tile(middle[cam], f"car {car} {cam}") for cam in CAMS]))
cv2.imwrite(str(OUT / "cars_per_camera.jpg"), np.vstack(rows))
print("\n5. picture saved in", OUT / "cars_per_camera.jpg")