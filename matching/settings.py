"""Paths, which tracks are matched, and how. Paths start at the project folder."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent       # the project folder
DATASET = ROOT / "dataset"
CAMS = ["cam01", "cam02", "cam03", "cam04"]
SPLITS = pd.read_csv(DATASET / "splits.csv").set_index("split")    # first_frame, last_frame of each split

TRACKS = "labels"                                   # "labels" = the perfect tracks, or a tracking run's name
REID = ROOT / "runs" / "transreid_256"              # the ReID run whose track fingerprints are used
MATCHER = "greedy"                                  # a file in matching/matchers/ (without .py)
RUN = ROOT / "runs" / f"{MATCHER}_on_{TRACKS}"      # where this matching run is saved
