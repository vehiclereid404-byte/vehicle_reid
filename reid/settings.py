"""Paths, and (later) which ReID model. Paths start at the project folder."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent       # the project folder
REID = ROOT / "dataset" / "reid"                    # the photos and crops.csv

MODEL = "transreid"                                 # a file in reid/models/ (without .py)
RUN = ROOT / "runs" / "transreid_256"               # where this run is saved (transreid_imagenet = the untrained one)
