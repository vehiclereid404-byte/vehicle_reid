"""Checks evaluate.py on the perfect tracks of val with answers whose score we know:
perfect -> 1.0; no matching (each track its own vehicle) -> the floor a matcher must beat; all one vehicle -> near 0."""
import pandas as pd
from evaluate import evaluate, load_tracks, load_truth
from settings import DATASET

truth, tracks = load_truth("val"), load_tracks("val")
ids = pd.read_csv(DATASET / "cross_camera" / "global_ids.csv")             # cam, track_id, global_id
answers = {"perfect: each track's true vehicle": ids.rename(columns={"global_id": "vehicle"}),
           "no matching: each track its own vehicle": ids.assign(vehicle=ids.cam + "_" + ids.track_id.astype(str)),
           "all one vehicle": ids.assign(vehicle=0)}
for name, answer in answers.items():
    guess = tracks.merge(answer[["cam", "track_id", "vehicle"]], on=["cam", "track_id"])
    print(f"{name:42} {evaluate(truth, guess)}")
