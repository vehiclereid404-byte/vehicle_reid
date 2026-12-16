"""The pipeline comparison: every tracker x ReID model, matched by the same matcher, graded the same way.
    python analysis/matching/compare.py val
    python analysis/matching/compare.py test        (once, at the end: every choice is fixed on val before)
-> work/matching_comparison_<split>.csv, the table printed, and each matching run saved like matching/match.py does
   (runs/greedy_<reid>_<variant>_on_<tracks>/<split>.csv).

The matcher is the one in matching/settings.py (chosen on val with analysis/matching/choose_variant.py), with each
ReID model's own threshold from THRESHOLDS. Nothing is tuned here.

Rows:
- the two pipelines: RF-DETR + BoT-SORT + TransReID (Udhay, Simon) and YOLOv9 + ByteTrack + OSNet x0.25 (Mila);
- the cross rows (each tracker with the other ReID model): they show whether a difference comes from detection and
  tracking or from ReID;
- the perfect tracks (labels) with both models: ReID and matching alone, no detection or tracking errors;
- "no matching" for every set of tracks: each track its own vehicle. Each tracker starts from its own floor (more
  broken tracks = lower floor), so the gain over it is shown too.
Two views of IDF1 (matching/evaluate.py): "on the road" (main: parked cars and other traffic left out, they are
neither right nor wrong) and "all boxes"."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]          # the project folder
sys.path.insert(0, str(ROOT / "matching"))          # to use the matching code
import evaluate                                          # noqa: E402
from matchers import greedy                              # noqa: E402
from settings import MATCHER, THRESHOLDS, VARIANT        # noqa: E402

TRACKS = ["botsort_on_rfdetr_medium_1280", "bytetrack_on_yolov9c_1280", "bytetrack_on_yolov9c_1280_stitched", "labels"]
MODELS = ["transreid_256", "osnet_x025_e20"]
PIPELINE = {("botsort_on_rfdetr_medium_1280", "transreid_256"): "pipeline A (Udhay, Simon)",
            ("bytetrack_on_yolov9c_1280", "osnet_x025_e20"): "pipeline B (Mila)",
            ("bytetrack_on_yolov9c_1280_stitched", "osnet_x025_e20"): "pipeline B, stitched"}


def inputs(tracks, reid, split):
    """One row per track (cam, track_id, first, last) and its fingerprint in the same order; None if this ReID run
    has no fingerprints of these tracks yet (reid/fingerprint_tracks.py)."""
    file = ROOT / "runs" / reid / "tracks" / tracks / f"{split}.npz"
    if not file.exists():
        return None, None
    saved = np.load(file)
    spans = evaluate.load_tracks(split).groupby(["cam", "track_id"]).frame.agg(first="min", last="max")
    return spans.loc[list(zip(saved["cam"], saved["track_id"]))].reset_index(), saved["fingerprint"]


def grade(truth, boxes, vehicles, split):
    """IDF1 in both views, for one guess (cam, track_id, vehicle)."""
    guess = boxes.merge(vehicles, on=["cam", "track_id"])
    return {"IDF1 on the road": evaluate.evaluate(*evaluate.fair(truth, guess, split))["IDF1"],
            "IDF1 all boxes": evaluate.evaluate(truth, guess)["IDF1"],
            "vehicles": vehicles.vehicle.nunique(), "true vehicles": truth.vehicle.nunique()}


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "val"
    truth = evaluate.load_truth(split)
    rows = []
    for tracks in TRACKS:
        evaluate.TRACKS = tracks                                        # load_tracks reads this setting
        boxes = evaluate.load_tracks(split)
        alone = boxes[["cam", "track_id"]].drop_duplicates()
        alone = alone.assign(vehicle=alone.cam + "_" + alone.track_id.astype(str))
        floor = grade(truth, boxes, alone, split)
        rows.append({"tracks": tracks, "reid": "-", "row": "no matching", "threshold": np.nan,
                     "tracks in split": len(alone), **floor})
        for reid in MODELS:
            t, fingerprints = inputs(tracks, reid, split)
            if t is None:
                print(f"skipped {reid} on {tracks}: no fingerprints yet")
                continue
            greedy.THRESHOLD = THRESHOLDS[reid]
            t["vehicle"] = greedy.match(t, fingerprints)
            run = ROOT / "runs" / f"{MATCHER}_{reid}_{VARIANT}_on_{tracks}"
            run.mkdir(exist_ok=True)
            t[["cam", "track_id", "vehicle"]].to_csv(run / f"{split}.csv", index=False)
            score = grade(truth, boxes, t[["cam", "track_id", "vehicle"]], split)
            score["gain over no matching"] = round(score["IDF1 on the road"] - floor["IDF1 on the road"], 4)
            rows.append({"tracks": tracks, "reid": reid, "row": PIPELINE.get((tracks, reid), "cross row" if tracks != "labels" else "perfect tracks"),
                         "threshold": THRESHOLDS[reid], "tracks in split": len(t), **score})
            print(f"{tracks} + {reid}: done")
    table = pd.DataFrame(rows)
    out = ROOT / "work" / f"matching_comparison_{split}.csv"
    out.parent.mkdir(exist_ok=True)
    table.to_csv(out, index=False)
    print(f"\n{split}, matcher {MATCHER} {VARIANT}")
    print(table.to_string(index=False))
    print("saved:", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
