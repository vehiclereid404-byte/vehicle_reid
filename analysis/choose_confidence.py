"""Precision, recall and F1 at every confidence cut-off, for moving cars on the road (val pictures).
The best cut-off has the highest F1: the best balance between missed cars and false alarms.
Draws work/choose_confidence.png."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent     # the project folder
sys.path.insert(0, str(ROOT / "detection"))       # to use the detection code
from evaluate import load_labels, match, on_road, select_part   # noqa: E402
from settings import RUN                                          # noqa: E402


def main():
    labels = load_labels("val")
    guesses = pd.read_csv(RUN / "predictions" / "val.csv")
    moving_on_road = (labels.state != "parked") & on_road(labels)
    guesses, targets = select_part(guesses[on_road(guesses)], labels, moving_on_road)
    guesses = match(guesses, targets)              # hit or false alarm, for every guess

    rows = []
    for cut in np.arange(0.05, 1.0, 0.05).round(2):
        kept = guesses[guesses.score >= cut]
        hits = int(kept.hit.sum())
        precision, recall = hits / max(len(kept), 1), hits / len(targets)
        rows.append({"cut-off": cut, "precision": precision, "recall": recall,
                     "F1": 2 * precision * recall / max(precision + recall, 1e-9),
                     "missed cars": len(targets) - hits, "false alarms": len(kept) - hits})
    table = pd.DataFrame(rows).round(3)
    best = table.loc[table.F1.idxmax()]
    print(f"run {RUN.name}, val, moving cars on the road ({len(targets)} cars)\n")
    print(table.to_string(index=False))
    print(f"\nbest F1 {best.F1} at cut-off {best['cut-off']}")

    for name in ["precision", "recall", "F1"]:
        plt.plot(table["cut-off"], table[name], marker="o", label=name)
    plt.axvline(best["cut-off"], color="grey", linestyle="--", label=f"best F1 at {best['cut-off']}")
    plt.xlabel("confidence cut-off")
    plt.ylim(0.8, 1.0)
    plt.legend()
    plt.title("Moving cars on the road (val)")
    plt.savefig(ROOT / "work" / "choose_confidence.png", dpi=120, bbox_inches="tight")


if __name__ == "__main__":
    main()
