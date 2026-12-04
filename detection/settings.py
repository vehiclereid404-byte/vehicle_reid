"""Paths and the choice of detector. Paths start at the project folder, so the same code runs
on this laptop and on the GPU computer (Windows or Linux)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent      # the project folder

DATASET = ROOT / "dataset"                          # the cleaned, split dataset
DATA = ROOT / "work" / "data"                       # training data, made by prepare_data.py
VIDEOS = ROOT / "videos"                            # the camera videos cam01.mp4 ... cam04.mp4 (from the shared drive)
IMAGE_SIZE = (1920, 1080)                           # training pictures: half of 4K

CAMS = ["cam01", "cam02", "cam03", "cam04"]
FRAMES = {"val": (1, 1350), "train": (1801, 6750), "test": (7201, 9000)}   # each split's frames (dataset/splits.csv)

DETECTOR = "rfdetr"                                 # a file in detection/detectors/ (without .py)
RUN = ROOT / "runs" / "rfdetr_medium_1280"          # where this run is saved; use a new name for a new run

CONFIDENCE = 0.5                                    # keep boxes with score >= this (chosen with analysis/detection/choose_confidence.py)