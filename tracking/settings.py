"""Paths, which boxes to track, and which tracker. Paths start at the project folder."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent       # the project folder
DATASET = ROOT / "dataset"
CAMS = ["cam01", "cam02", "cam03", "cam04"]
SPLITS = pd.read_csv(DATASET / "splits.csv").set_index("split")    # first_frame, last_frame of each split

TRACKER = "bytetrack"                                 # a file in tracking/trackers/ (without .py): botsort, bytetrack
BOXES = "yolov9c_1280"                        # rfdetr_medium_1280, "labels" = the perfect boxes, or a detection run's name
RUN = ROOT / "runs" / f"{TRACKER}_on_{BOXES}"       # where this tracking run is saved
# ByteTrack on YOLOv9 has two saved runs: bytetrack_on_yolov9c_1280 (tuned settings, used in the pipeline comparison)
# and bytetrack_default_on_yolov9c_1280 (the default settings in trackers/bytetrack.py). Running ByteTrack with the
# defaults writes to bytetrack_on_yolov9c_1280: change RUN first, or it overwrites the comparison run.