"""Paths, and which ReID model and run. Paths start at the project folder."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent       # the project folder
REID = ROOT / "dataset" / "reid"                    # the photos and crops.csv

# Which run (runs/<name>/) and which model file (reid/models/<model>.py) it belongs to. The default is TransReID;
# another run is chosen without editing this file, e.g.
#     REID_RUN=osnet_x025_e20 python reid/fingerprint_tracks.py labels val
RUNS = {"transreid_256": "transreid",               # TransReID, trained (Udhay)
        "transreid_imagenet": "transreid",          # TransReID before training (ImageNet weights only)
        "osnet_x025_e20": "osnet"}                  # OSNet x0.25, 20 epochs on Colab (Mila)
RUN = ROOT / "runs" / os.environ.get("REID_RUN", "transreid_256")    # where this run is saved
MODEL = RUNS[RUN.name]                              # a file in reid/models/ (without .py)
