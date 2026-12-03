"""Runs the trained detector on the pictures of the splits given (default: val and train), for example
    python detection/predict.py test
Saves the boxes in 4K pixels for evaluate.py."""
import importlib
import sys

import pandas as pd
from PIL import Image
from settings import DATA, DETECTOR, RUN

COLUMNS = ["image", "x1", "y1", "x2", "y2", "score"]


def main():
    detector = importlib.import_module(f"detectors.{DETECTOR}")
    model = detector.load(RUN)
    (RUN / "predictions").mkdir(exist_ok=True)
    for split in sys.argv[1:] or ["val", "train"]:
        folder = "valid" if split == "val" else split
        rows = []
        for path in sorted((DATA / folder / "images").glob("*.jpg")):
            image = Image.open(path).convert("RGB")
            to_4k = 3840 / image.width                       # pictures are half size, labels are 4K
            for x1, y1, x2, y2, score in detector.predict(model, image):
                rows.append([path.name, x1 * to_4k, y1 * to_4k, x2 * to_4k, y2 * to_4k, score])
        pd.DataFrame(rows, columns=COLUMNS).to_csv(RUN / "predictions" / f"{split}.csv", index=False)
        print(split, "done:", len(rows), "boxes")


if __name__ == "__main__":
    main()
