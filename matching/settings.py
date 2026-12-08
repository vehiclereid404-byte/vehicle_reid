"""Paths, which tracks are matched, and how. Paths start at the project folder."""
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent       # the project folder
DATASET = ROOT / "dataset"
CAMS = ["cam01", "cam02", "cam03", "cam04"]
SPLITS = pd.read_csv(DATASET / "splits.csv").set_index("split")    # first_frame, last_frame of each split

# Which tracks and which ReID run; chosen without editing this file, e.g.
#     TRACKS=bytetrack_on_yolov9c_1280 REID_RUN=osnet_x025_e20 python matching/match.py val
TRACKS = os.environ.get("TRACKS", "labels")         # "labels" = the perfect tracks, or a tracking run's name
REID = ROOT / "runs" / os.environ.get("REID_RUN", "transreid_256")    # the ReID run whose track fingerprints are used
MATCHER = "greedy"                                  # a file in matching/matchers/ (without .py)

# How the greedy matcher decides (matching/matchers/greedy.py). The values below were chosen on val (perfect
# tracks) for both ReID models together by analysis/matching/choose_variant.py: all + learned + no chains
# (the idea of Mila's AppearanceTimeMatcher). Chosen again on 2026-12-08 after the no-chains fix in greedy.py;
# before the fix the sweep had picked neighbours + fixed + no chains.
# Udhay's original matcher: PAIRS = "neighbours", WINDOWS = "fixed", CHAINS = True.
PAIRS = "all"               # "neighbours": only cam01-cam02, cam02-cam03, cam03-cam04 can be joined
                            # "all": any two cameras, e.g. cam01-cam03 (a car that passes cam02 unseen)
WINDOWS = "learned"         # "fixed": 20-65 s between leaving one camera and appearing on the next, for every pair
                            # "learned": a range per ordered camera pair, from matching/travel_times_train.json
CHAINS = False              # True: A~B and B~C join A, B and C, even if A and C look different
                            # False: every pair of tracks in a vehicle must pass the threshold and the time check
THRESHOLDS = {              # the lowest similarity that still joins two tracks, per ReID run (chosen on val:
    "transreid_256": 0.70,  # each model's similarities have their own scale, so each gets its own threshold)
    "osnet_x025_e20": 0.80,
}
TRAVEL_TIMES = ROOT / "matching" / "travel_times_train.json"     # made by matching/travel_times.py (train split)

# Where this matching run is saved. Udhay's original settings keep his original name (runs/greedy_on_labels), so
# his results stay where they are; any other setting gets a name that says which ReID run and variant it is, e.g.
# runs/greedy_osnet_x1_0_all-learned-nochains_on_labels.
VARIANT = f"{PAIRS}-{WINDOWS}-{'chains' if CHAINS else 'nochains'}"
ORIGINAL = REID.name == "transreid_256" and VARIANT == "neighbours-fixed-chains"
RUN = ROOT / "runs" / (f"{MATCHER}_on_{TRACKS}" if ORIGINAL else f"{MATCHER}_{REID.name}_{VARIANT}_on_{TRACKS}")
