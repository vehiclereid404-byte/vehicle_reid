"""Looks at the cross-camera labels: which camera cars go to next, how many seconds that takes, and whether two
cameras see the same car at the same moment. Uses only the frames before the test block (test stays unseen)."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]          # the project folder
DATASET = ROOT / "dataset"
CAMS = ["cam01", "cam02", "cam03", "cam04"]
FPS = 15
BEFORE_TEST = pd.read_csv(DATASET / "splits.csv").set_index("split").loc["test", "first_frame"]

# one row per vehicle and camera: the first and last frame it is seen there
ids = pd.read_csv(DATASET / "cross_camera" / "global_ids.csv")              # cam, track_id, global_id
visits = []
for cam in CAMS:
    t = pd.read_csv(DATASET / "tracking" / f"{cam}.csv")                    # frame, track_id, x, y, w, h, cls
    t = t[t.frame < BEFORE_TEST].merge(ids[ids.cam == cam], on="track_id")
    visits.append(t.groupby("global_id").frame.agg(first="min", last="max").assign(cam=cam).reset_index())
visits = pd.concat(visits).sort_values(["global_id", "first"])

# 1. how many cameras see each vehicle
cams = visits.groupby("global_id").cam.nunique()
print("1. vehicles seen by 1, 2, 3, 4 cameras:", cams.value_counts().sort_index().to_dict())

# 2. the routes: the cameras of each vehicle, in the order it is seen
routes = visits.groupby("global_id").cam.agg(" -> ".join)
print("\n2. most common routes (vehicles seen by 2+ cameras)")
print(routes[cams > 1].value_counts().head(12).to_string())

# 3. from one camera to the next: how many seconds between leaving one and appearing on the next
#    (negative: both cameras see the car at the same moment)
after = visits.groupby("global_id").shift(-1)                               # the same vehicle's next camera
moves = pd.DataFrame({"from": visits.cam, "to": after.cam, "seconds": (after["first"] - visits["last"]) / FPS}).dropna()
print("\n3. seconds from leaving one camera to appearing on the next")
table = moves.groupby(["from", "to"]).seconds.describe(percentiles=[0.05, 0.5, 0.95])
table["seen by both at once"] = moves.groupby(["from", "to"]).seconds.apply(lambda s: f"{100 * (s < 0).mean():.0f}%")
print(table.round(1).to_string())
