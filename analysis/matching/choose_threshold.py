"""IDF1 on val for every similarity threshold of the greedy matcher (perfect tracks or a tracking run's, as set in
matching/settings.py). The best threshold has the highest IDF1 on the road: the best balance between joining look-alikes and
missing real pairs."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]          # the project folder
sys.path.insert(0, str(ROOT / "matching"))          # to use the matching code
from evaluate import evaluate, load_tracks, load_truth, fair   # noqa: E402
from match import load_inputs                            # noqa: E402
from matchers import greedy                              # noqa: E402


def main():
    truth, boxes = load_truth("val"), load_tracks("val")
    tracks, fingerprints = load_inputs("val")
    rows = []
    for threshold in np.arange(0.3, 1.0, 0.05).round(2):
        greedy.THRESHOLD = threshold
        guess = boxes.merge(tracks.assign(vehicle=greedy.match(tracks, fingerprints)), on=["cam", "track_id"])
        rows.append({"threshold": threshold, **evaluate(*fair(truth, guess, "val"))})
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
