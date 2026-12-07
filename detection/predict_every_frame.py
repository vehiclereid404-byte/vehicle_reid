"""Runs the trained detector on every frame of a split's videos, for tracking (not for mAP).
Needs the camera videos in VIDEOS below (not in the DVC dataset - copy them from the team's shared drive).
    python detection/predict_every_frame.py val
Saves runs/<run>/every_frame/<split>/<cam>.csv: frame, x1, y1, x2, y2, score."""
import importlib
import sys

import cv2
import pandas as pd
from PIL import Image
from settings import DETECTOR, RUN, ROOT

CAMS = ["cam01", "cam02", "cam03", "cam04"]
VIDEOS = ROOT / "videos"              # cam01.mp4 .. cam04.mp4
SPLITS = pd.read_csv(ROOT / "dataset" / "splits.csv").set_index("split")   # first_frame, last_frame
TRACK_CONFIDENCE = 0.1                # ByteTrack drops boxes below its own LOW=0.1 anyway, so no point going lower


def frames(video_path, first, last):
    """Yields (frame, picture) for frame numbers first..last (1-based, as in the dataset)."""
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, first - 1)
    for frame in range(first, last + 1):
        ok, image = cap.read()
        if not ok:
            raise RuntimeError(f"{video_path}: couldn't read frame {frame}")
        yield frame, Image.fromarray(image[:, :, ::-1])   # BGR -> RGB
    cap.release()


def main():
    detector = importlib.import_module(f"detectors.{DETECTOR}")
    model = detector.load(RUN)
    for split in sys.argv[1:] or ["val"]:
        first, last = SPLITS.loc[split]
        (RUN / "every_frame" / split).mkdir(parents=True, exist_ok=True)
        for cam in CAMS:
            rows = []
            for frame, image in frames(VIDEOS / f"{cam}.mp4", first, last):
                for x1, y1, x2, y2, score in detector.predict(model, image):
                    if score >= TRACK_CONFIDENCE:
                        rows.append([frame, x1, y1, x2, y2, score])
            pd.DataFrame(rows, columns=["frame", "x1", "y1", "x2", "y2", "score"]).to_csv(
                RUN / "every_frame" / split / f"{cam}.csv", index=False)
            print(split, cam, "done:", len(rows), "boxes")


if __name__ == "__main__":
    main()
