"""Runs the trained detector on every frame of a split's frames, read straight from the videos, for example
    python detection/predict_video.py val test
Saves runs/<run>/every_frame/<split>/<cam>.csv: frame, x1, y1, x2, y2, score (4K pixels), for the tracker."""
import importlib
import sys

import cv2
import pandas as pd
from PIL import Image
from settings import CAMS, DETECTOR, FRAMES, IMAGE_SIZE, RUN, VIDEOS

KEEP = 0.1                    # keep boxes down to this confidence: the tracker uses the unsure ones too
COLUMNS = ["frame", "x1", "y1", "x2", "y2", "score"]


def read_frames(video, first, last):
    """Frames first..last of a video (frame 1 = its first frame), read in order so that no frame is skipped."""
    capture = cv2.VideoCapture(str(video))
    for frame in range(1, last + 1):
        if frame < first:
            capture.grab()                         # move on without converting the picture: faster
            continue
        ok, picture = capture.read()
        if not ok:
            raise RuntimeError(f"{video} ends before frame {frame}")
        yield frame, picture
    capture.release()


def main():
    detector = importlib.import_module(f"detectors.{DETECTOR}")
    model = detector.load(RUN)
    for split in sys.argv[1:] or ["val", "test"]:
        first, last = FRAMES[split]
        out = RUN / "every_frame" / split
        out.mkdir(parents=True, exist_ok=True)
        for cam in CAMS:
            rows = []
            for frame, picture in read_frames(VIDEOS / f"{cam}.mp4", first, last):
                small = cv2.resize(picture, IMAGE_SIZE, interpolation=cv2.INTER_AREA)    # shrunk as in training
                to_4k = picture.shape[1] / small.shape[1]
                image = Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
                for x1, y1, x2, y2, score in detector.predict(model, image):
                    if score >= KEEP:
                        rows.append([frame, x1 * to_4k, y1 * to_4k, x2 * to_4k, y2 * to_4k, score])
                if frame % 500 == 0:
                    print(f"  {split} {cam}: frame {frame} of {last}")
            pd.DataFrame(rows, columns=COLUMNS).to_csv(out / f"{cam}.csv", index=False)
            print(split, cam, "done:", len(rows), "boxes")


if __name__ == "__main__":
    main()
