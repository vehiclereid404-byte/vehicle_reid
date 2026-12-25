"""ROI idea, work package 1: where the small moving cars are on each camera, and where the full-frame
detectors miss them. Val only. Pictures and CSVs go to work/spatial_analysis/."""
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                             # save pictures without opening windows
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]        # the project folder
sys.path.insert(0, str(ROOT / "detection"))       # to use the detection code
from evaluate import ROAD, iou, load_labels, on_road   # noqa: E402  the same rules as the grading
from settings import CAMS, DATASET                      # noqa: E402

OUT = ROOT / "work" / "spatial_analysis"
SMALL = [32, 40, 49, 64]          # a car is "small" when its box is less tall than this (4K pixels)
MAIN = 49                         # the one used in the pictures: the median car height
CELL = 240                        # grid cells of 240 x 240 px: 16 x 9 cells per 4K frame
MIN_CARS = 5                      # cells with fewer cars get no share or miss rate (too few to trust)
RUNS = ["detr_r18_800", "detr_r18_1088x1920", "rfdetr_medium_1280"]   # full-frame detectors on val
MAIN_RUN = "detr_r18_1088x1920"   # the DETR whose misses the ROIs should fix
CONFIDENCE = 0.5                  # the same cut-off as evaluate.py
ROI_SIZES = {"1920x1080 (2x zoom)": (1920, 1080), "1280x720 (3x zoom)": (1280, 720)}  # first ROI candidates
COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # one per camera, always in this order


def found(cars, run):
    """True for each car that a box of the run overlaps by IoU >= 0.5 (boxes on the road, score >= 0.5)."""
    guesses = pd.read_csv(ROOT / "runs" / run / "predictions" / "val.csv")
    guesses = guesses[guesses.score >= CONFIDENCE]
    guesses = guesses[on_road(guesses)]
    boxes = {img: g[["x1", "y1", "x2", "y2"]].to_numpy() for img, g in guesses.groupby("image")}
    return [c.image in boxes and iou(np.array([c.x1, c.y1, c.x2, c.y2]), boxes[c.image]).max() >= 0.5
            for c in cars.itertuples()]


def moving_cars():
    """Moving cars on the road in the val pictures, with size, grid cell and which detectors found them."""
    labels = load_labels("val")
    cars = labels[(labels.state != "parked") & on_road(labels)].copy()
    cars["cam"] = cars.image.str[:5]
    cars["w"], cars["h"] = cars.x2 - cars.x1, cars.y2 - cars.y1
    cars["area"] = cars.w * cars.h
    cars["col"] = ((cars.x1 + cars.x2) / 2 // CELL).clip(0, 15).astype(int)    # cell of the box centre
    cars["row"] = ((cars.y1 + cars.y2) / 2 // CELL).clip(0, 8).astype(int)
    for run in RUNS:
        cars[f"found_{run}"] = found(cars, run)
    return cars


def count(cars):
    """Number of cars per grid cell: a 9 x 16 table."""
    table = np.zeros((9, 16))
    np.add.at(table, (cars.row.to_numpy(), cars.col.to_numpy()), 1)
    return table


def share(part, whole):
    """part / whole per cell; empty (NaN) where whole has fewer than MIN_CARS cars."""
    n = count(whole)
    return np.where(n >= MIN_CARS, count(part) / np.maximum(n, 1), np.nan)


def panel(ax, cam, table, title, cmap, vmax=None, counts=False):
    """The camera's val frame, darkened, with the table drawn over it. Empty (NaN) cells stay clear.
    counts=True uses a square-root colour scale, so cells with few cars still show next to busy ones."""
    frame = cv2.imread(str(DATASET / "detection" / "images" / "val" / f"{cam}_000001.jpg"))
    frame = cv2.cvtColor(cv2.resize(frame, (960, 540)), cv2.COLOR_BGR2RGB)
    ax.imshow((frame * 0.55).astype(np.uint8), extent=(0, 3840, 2160, 0))
    if np.isnan(table).all():                     # nothing to draw: just the frame
        shown = None
    else:
        norm = PowerNorm(0.5, vmin=0, vmax=vmax) if counts else None
        shown = ax.imshow(np.ma.masked_invalid(table), extent=(0, 3840, 2160, 0), cmap=cmap, alpha=0.8,
                          norm=norm, vmin=None if counts else 0, vmax=None if counts else vmax)
    for polygon in ROAD[cam]:                     # the road area, as an outline
        p = np.array(polygon + [polygon[0]])
        ax.plot(p[:, 0], p[:, 1], color="white", linewidth=0.7)
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    if shown is not None:
        plt.colorbar(shown, ax=ax, fraction=0.025, pad=0.01)


def heatmaps(cars, cam):
    """Six maps of one camera: cars, small cars, share of small cars, and where the DETRs miss."""
    one = cars[cars.cam == cam]
    small = one[one.h < MAIN]
    missed = {run: one[~one[f"found_{run}"]] for run in RUNS}
    most_missed = max(count(missed["detr_r18_800"]).max(), 1)
    fig, axes = plt.subplots(2, 3, figsize=(20, 8))
    panel(axes[0, 0], cam, np.where(count(one) > 0, count(one), np.nan), "moving cars per cell", "Blues", counts=True)
    panel(axes[0, 1], cam, np.where(count(small) > 0, count(small), np.nan),
          f"small cars (< {MAIN} px tall) per cell", "Blues", counts=True)
    panel(axes[0, 2], cam, share(small, one), f"share of small cars (cells with >= {MIN_CARS} cars)",
          "Purples", vmax=1)
    for ax, run in zip(axes[1, :2], ["detr_r18_800", MAIN_RUN]):
        n = count(missed[run])
        panel(ax, cam, np.where(n > 0, n, np.nan), f"cars missed by {run} per cell", "Oranges",
              vmax=most_missed, counts=True)
    panel(axes[1, 2], cam, share(missed[MAIN_RUN], one), f"miss rate of {MAIN_RUN}", "Oranges", vmax=1)
    fig.suptitle(f"{cam}, val: {len(one)} moving cars on the road, {len(small)} small", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / f"{cam}_heatmaps.png", dpi=90)
    plt.close(fig)


def share_by_threshold(cars):
    """Share of small cars per cell, for every camera (rows) and every small-car threshold (columns)."""
    fig, axes = plt.subplots(len(CAMS), len(SMALL), figsize=(22, 12))
    for i, cam in enumerate(CAMS):
        one = cars[cars.cam == cam]
        for j, limit in enumerate(SMALL):
            panel(axes[i, j], cam, share(one[one.h < limit], one), f"{cam}: share < {limit} px", "Purples", vmax=1)
    fig.tight_layout()
    fig.savefig(OUT / "small_share_by_threshold.png", dpi=80)
    plt.close(fig)


def size_plots(cars):
    """Height, width and area of the moving cars, one line per camera."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
    for ax, column, low, high in [(axes[0], "h", 5, 1000), (axes[1], "w", 5, 2000), (axes[2], "area", 25, 2e6)]:
        bins = np.logspace(np.log10(low), np.log10(high), 50)
        for cam, colour in zip(CAMS, COLOURS):
            ax.hist(cars[cars.cam == cam][column], bins=bins, histtype="step", linewidth=2, color=colour, label=cam)
        ax.set_xscale("log")
        ax.set_ylabel("cars")
        ax.spines[["top", "right"]].set_visible(False)
    for limit in SMALL:
        axes[0].axvline(limit, color="#9c9c9c", linestyle="--", linewidth=1)
        axes[0].text(limit, axes[0].get_ylim()[1], f" {limit}", fontsize=8, color="#555555", va="top")
    axes[0].set_xlabel("box height (4K px); dashed: small-car thresholds")
    axes[1].set_xlabel("box width (4K px)")
    axes[2].set_xlabel("box area (4K px²)")
    axes[0].legend(frameon=False)
    fig.suptitle("Moving cars on the road, val", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "size_distributions.png", dpi=90)
    plt.close(fig)


def best_windows(cars, size, k=3, step=120):
    """Up to k windows of this size, chosen one by one: each takes the most small cars not covered yet.
    A car counts as covered only when its whole box is inside the window."""
    w, h = size
    xs = np.unique(np.append(np.arange(0, 3840 - w + 1, step), 3840 - w))
    ys = np.unique(np.append(np.arange(0, 2160 - h + 1, step), 2160 - h))
    X, Y = [a.ravel()[:, None] for a in np.meshgrid(xs, ys)]
    inside = ((cars.x1.to_numpy() >= X) & (cars.y1.to_numpy() >= Y)
              & (cars.x2.to_numpy() <= X + w) & (cars.y2.to_numpy() <= Y + h))   # windows x cars
    covered = np.zeros(len(cars), dtype=bool)
    small = cars.h.to_numpy() < MAIN
    windows = []
    for _ in range(k):
        gain = (inside & ~covered & small).sum(axis=1)
        if gain.max() == 0:                      # every small car is covered: no more windows needed
            break
        best = gain.argmax()
        covered |= inside[best]
        windows.append((int(X[best, 0]), int(Y[best, 0]), covered.copy()))
    return windows


def roi_candidates(cars):
    """First ROI candidates per camera and size, drawn and saved; coverage numbers go to a list of rows."""
    rows = []
    for cam in CAMS:
        one = cars[cars.cam == cam].reset_index(drop=True)
        small = one.h.to_numpy() < MAIN
        missed = small & ~one[f"found_{MAIN_RUN}"].to_numpy()
        fig, axes = plt.subplots(1, len(ROI_SIZES), figsize=(20, 6))
        for ax, (name, (w, h)) in zip(axes, ROI_SIZES.items()):
            panel(ax, cam, np.full((9, 16), np.nan), f"{cam}: ROI candidates {name}", "Blues")
            centre_x, centre_y = (one.x1 + one.x2) / 2, (one.y1 + one.y2) / 2
            ax.scatter(centre_x[small & ~missed], centre_y[small & ~missed], s=10, color=COLOURS[0], marker="o",
                       label=f"small, found by {MAIN_RUN}")
            ax.scatter(centre_x[missed], centre_y[missed], s=18, color=COLOURS[1], marker="x",
                       label=f"small, missed by {MAIN_RUN}")
            for k, (x, y, covered) in enumerate(best_windows(one, (w, h)), start=1):
                rows.append({"cam": cam, "roi_size": name, "rois": k, "x1": x, "y1": y, "x2": x + w, "y2": y + h,
                             "small_cars": int(small.sum()),
                             "small_covered_%": round(100 * (covered & small).sum() / max(small.sum(), 1), 1),
                             "missed_small_covered_%": round(100 * (covered & missed).sum() / max(missed.sum(), 1), 1),
                             "all_cars_covered_%": round(100 * covered.mean(), 1),
                             "frame_area_%": round(100 * k * w * h / (3840 * 2160), 1)})
                ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, edgecolor="white", linewidth=2))
                ax.text(x + 30, y + h - 60, f"ROI {k}: {rows[-1]['small_covered_%']:.0f}%",
                        color="white", fontsize=9, fontweight="bold")
            ax.legend(loc="lower left", fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / f"{cam}_roi_candidates.png", dpi=90)
        plt.close(fig)
    return pd.DataFrame(rows)


def most_cells(small, part=0.8):
    """How many grid cells hold `part` of the small cars: few cells = small cars are bunched together."""
    n = np.sort(count(small).ravel())[::-1]
    return int(np.searchsorted(np.cumsum(n), part * n.sum()) + 1) if n.sum() else 0


def summary(cars):
    """One row per camera and threshold: how many small cars, how bunched, and how many each detector finds."""
    rows = []
    for cam in CAMS + ["all"]:
        one = cars if cam == "all" else cars[cars.cam == cam]
        for limit in SMALL:
            small = one[one.h < limit]
            row = {"cam": cam, "small_if_under_px": limit, "moving_cars": len(one), "small_cars": len(small),
                   "small_%": round(100 * len(small) / len(one), 1),
                   "cells_with_cars": int((count(one) > 0).sum()) if cam != "all" else None,
                   "cells_with_80%_of_small": most_cells(small) if cam != "all" else None,
                   "median_h": one.h.median(), "median_w": one.w.median(), "median_area": one.area.median()}
            for run in RUNS:
                row[f"recall_all_{run}"] = round(one[f"found_{run}"].mean(), 3)
                row[f"recall_small_{run}"] = round(small[f"found_{run}"].mean(), 3) if len(small) else None
            rows.append(row)
    return pd.DataFrame(rows)


def cells(cars):
    """One row per camera and grid cell that has cars: counts, small-car shares and misses."""
    rows = []
    for cam in CAMS:
        one = cars[cars.cam == cam]
        n = count(one)
        tables = {f"small_{t}": count(one[one.h < t]) for t in SMALL}
        tables.update({f"missed_{run}": count(one[~one[f"found_{run}"]]) for run in RUNS})
        tables.update({f"missed_small_{MAIN}_{run}": count(one[(one.h < MAIN) & ~one[f"found_{run}"]]) for run in RUNS})
        for r, c in zip(*np.nonzero(n)):
            row = {"cam": cam, "row": r, "col": c, "x1": c * CELL, "y1": r * CELL, "x2": (c + 1) * CELL,
                   "y2": (r + 1) * CELL, "moving_cars": int(n[r, c])}
            row.update({name: int(t[r, c]) for name, t in tables.items()})
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cars = moving_cars()
    cars.to_csv(OUT / "cars.csv", index=False)
    table = summary(cars)
    table.to_csv(OUT / "summary.csv", index=False)
    cells(cars).to_csv(OUT / "cells.csv", index=False)
    rois = roi_candidates(cars)
    rois.to_csv(OUT / "roi_candidates.csv", index=False)
    size_plots(cars)
    share_by_threshold(cars)
    for cam in CAMS:
        heatmaps(cars, cam)
    pd.set_option("display.width", 250)
    print(table[["cam", "small_if_under_px", "moving_cars", "small_cars", "small_%", "cells_with_cars",
                 "cells_with_80%_of_small"] + [f"recall_small_{run}" for run in RUNS]].to_string(index=False))
    print()
    print(rois.drop(columns=["x2", "y2"]).to_string(index=False))
    print("done:", OUT)


if __name__ == "__main__":
    main()
