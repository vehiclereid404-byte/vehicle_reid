"""ROI idea, work packages 2-4 on the val pictures: the same detector on the full frame plus fixed windows
(detection/rois.py). Every configuration is graded with evaluate.py's rules. Results: work/roi_experiments/<run>/
    DETECTOR=detr DET_RUN=detr_r18_800 python analysis/detection/roi_experiments.py"""
import importlib
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                             # save pictures without opening windows
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]        # the project folder
sys.path.insert(0, str(ROOT / "detection"))       # to use the detection code
import rois                                                       # noqa: E402
from evaluate import evaluate_part, load_labels, on_road          # noqa: E402
from settings import CAMS, DATA, DATASET, DETECTOR, RUN           # noqa: E402

OUT = ROOT / "work" / "roi_experiments" / RUN.name
SMALL = [32, 49, 64]          # "small" = box less tall than this, in 4K pixels (49 = median car height)
MAIN = 49
MIN_GAIN = 0.02               # configuration F keeps a window only if it adds this much small-car recall
COLUMNS = ["image", "x1", "y1", "x2", "y2", "score"]


def window_boxes():
    """Boxes of every window of every val picture (4K pixels), worked out once and saved;
    also the time of one pass and the model's number of weights."""
    if (OUT / "windows_val.csv").exists():
        return pd.read_csv(OUT / "windows_val.csv"), json.loads((OUT / "cost.json").read_text())
    detector = importlib.import_module(f"detectors.{DETECTOR}")
    model = detector.load(RUN)
    rows, window_seconds = [], []
    pictures = sorted((DATASET / "detection" / "images" / "val").glob("*.jpg"))
    for i, picture in enumerate(pictures, start=1):
        frame = Image.open(picture).convert("RGB")           # the 4K original: the windows need its detail
        for k, window in enumerate(rois.WINDOWS[picture.name[:5]], start=1):
            start = time.perf_counter()
            rows += [[picture.name, k, *box] for box in rois.predict_window(detector, model, frame, window)]
            window_seconds.append(time.perf_counter() - start)
        if i % 50 == 0:
            print(f"  windows: {i} of {len(pictures)} pictures")
    full_seconds = []
    for picture in sorted((DATA / "valid" / "images").glob("*.jpg"))[:20]:   # a full-frame pass, for comparison
        image = Image.open(picture).convert("RGB")
        start = time.perf_counter()
        detector.predict(model, image)
        full_seconds.append(time.perf_counter() - start)
    cost = {"weights": sum(p.numel() for p in model.parameters()),
            "seconds_full": sum(full_seconds) / len(full_seconds),
            "seconds_window": sum(window_seconds) / len(window_seconds),
            "device": str(next(model.parameters()).device)}
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["image", "window"] + COLUMNS[1:]).to_csv(OUT / "windows_val.csv", index=False)
    (OUT / "cost.json").write_text(json.dumps(cost, indent=2))
    return pd.read_csv(OUT / "windows_val.csv"), cost


def combine(full, windows, chosen, use_full=True):
    """Full-frame boxes (if use_full) plus the boxes of the chosen windows {cam: [window numbers]},
    merged per picture so that a car found twice is kept once."""
    picked = windows[[k in chosen.get(image[:5], []) for image, k in zip(windows.image, windows.window)]]
    boxes = pd.concat(([full] if use_full else []) + [picked[COLUMNS]])
    rows = []
    for image, group in boxes.groupby("image"):
        rows += [[image, *box] for box in rois.merge(group[COLUMNS[1:]].values.tolist())]
    return pd.DataFrame(rows, columns=COLUMNS)


def grade(guesses, labels, moving):
    """evaluate.py's rules on moving cars on the road: all of them, the small ones, and small per camera.
    Small precision: only guesses that are small themselves (a small box on a bigger moving car is left out)."""
    guesses = guesses[on_road(guesses)]
    height, guess_height = labels.y2 - labels.y1, guesses.y2 - guesses.y1
    everything = evaluate_part(guesses, labels, moving)
    row = {"mAP@0.5": everything["mAP@0.5"], "recall": everything["recall"], "precision": everything["precision"]}
    for limit in SMALL:
        target = moving & (height < limit)
        small = evaluate_part(guesses, labels, target)
        row[f"small{limit}_mAP@0.5"] = small["mAP@0.5"]
        row[f"small{limit}_recall"] = small["recall"]
        row[f"small{limit}_precision"] = evaluate_part(guesses[guess_height < limit], labels, target)["precision"]
    for cam in CAMS:
        mine, theirs = labels.image.str[:5] == cam, guesses.image.str[:5] == cam
        row[f"{cam}_small{MAIN}_recall"] = evaluate_part(guesses[theirs], labels[mine],
                                                         (moving & (height < MAIN))[mine])["recall"]
    return row


def choose_per_camera(full, windows, labels, moving):
    """Configuration F: per camera, add the windows one by one (best first) and keep a window only if it
    raises that camera's small-car recall by at least MIN_GAIN."""
    small = moving & (labels.y2 - labels.y1 < MAIN)
    chosen = {}
    for cam in CAMS:
        mine = labels.image.str[:5] == cam
        keep = []

        def recall(numbers):
            guesses = combine(full[full.image.str[:5] == cam], windows, {cam: numbers})
            return evaluate_part(guesses[on_road(guesses)], labels[mine], small[mine])["recall"]

        best = recall([])
        for k in range(1, len(rois.WINDOWS[cam]) + 1):
            if (score := recall(keep + [k])) - best >= MIN_GAIN:
                keep, best = keep + [k], score
        chosen[cam] = keep
    return chosen


def main():
    labels = load_labels("val")
    moving = (labels.state != "parked") & on_road(labels)
    full = pd.read_csv(RUN / "predictions" / "val.csv")      # full-frame boxes from detection/predict.py
    windows, cost = window_boxes()
    every = {cam: list(range(1, len(w) + 1)) for cam, w in rois.WINDOWS.items()}
    configs = {                                               # name: (windows per camera, full frame too?)
        "A full frame": ({}, True),
        "A2 full frame + merge": ({}, True),
        "B full + 1 window": ({cam: [1] for cam in CAMS}, True),
        "C full + 2 windows": ({cam: [1, 2] for cam in CAMS}, True),
        "D full + all windows": (every, True),
        "E windows only": (every, False),
        "F full + chosen windows": (choose_per_camera(full, windows, labels, moving), True),
    }
    rows = []
    for name, (chosen, use_full) in configs.items():
        guesses = full if name.startswith("A ") else combine(full, windows, chosen, use_full)
        passes = {cam: int(use_full) + len(chosen.get(cam, [])) for cam in CAMS}
        per_frame = sum(passes.values()) / len(CAMS)
        seconds = int(use_full) * cost["seconds_full"] + (per_frame - int(use_full)) * cost["seconds_window"]
        rows.append({"config": name, "passes_per_frame": per_frame, "seconds_per_frame": round(seconds, 3),
                     "windows": json.dumps(chosen), **grade(guesses, labels, moving)})
        guesses.to_csv(OUT / f"{name.split()[0]}_val.csv", index=False)
        print(f"  {name}: done")
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "metrics.csv", index=False)
    (OUT / "configs.json").write_text(json.dumps({"run": RUN.name, "windows": rois.WINDOWS, "edge": rois.EDGE,
                                                  "overlap": rois.OVERLAP, "min_gain": MIN_GAIN, **cost}, indent=2))

    fig, ax = plt.subplots(figsize=(7, 4.5))                  # what each extra pass buys
    ax.plot(table.passes_per_frame, table[f"small{MAIN}_recall"], "o", color="#257de0")
    for r in table.itertuples():
        ax.annotate(r.config.split()[0], (r.passes_per_frame, getattr(r, f"small{MAIN}_recall")),
                    textcoords="offset points", xytext=(6, 4), fontsize=9)
    ax.set_xlabel("passes of the detector per frame (average over the cameras)")
    ax.set_ylabel(f"recall of small cars (< {MAIN} px), val")
    ax.set_title(f"{RUN.name}: small-car recall against cost")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "recall_vs_cost.png", dpi=100)

    pd.set_option("display.width", 250)
    print(table[["config", "passes_per_frame", "seconds_per_frame", "mAP@0.5", "recall", "precision",
                 f"small{MAIN}_recall", f"small{MAIN}_precision", f"small{MAIN}_mAP@0.5"]].to_string(index=False))
    print("weights:", cost["weights"], "| one pass on", cost["device"], f"{cost['seconds_full']:.2f} s (full),",
          f"{cost['seconds_window']:.2f} s (window)")


if __name__ == "__main__":
    main()
