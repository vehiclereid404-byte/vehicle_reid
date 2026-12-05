"""Track-level ReID score: each track (one embedding) searches the other cameras' tracks for the same vehicle.

    python -m src.evaluation.reid_track_eval --run transreid_s3_gt
    python -m src.evaluation.reid_track_eval --run transreid_s3_botsort --labels data/interim/track_gt_ids/botsort.csv

Reads outputs/reid/<run>/<cam>.npz.
Label = vehicle_id from the ReID split (global_id with the identity fixes), else global_id.
- gt tracks: looked up by the gt track id.
- predicted tracks (--labels): the vehicle_id that src.evaluation.assign_gt_ids gave them. A track without one
  (parked car, false track) gets its own negative id: it is never a query, but stays in the gallery as a distractor.
Writes reports/metrics/reid_tracks_<run>.json.
"""
import argparse

import numpy as np
import pandas as pd

from src.common.config import ROOT
from src.common.io import load_embeddings
from src.evaluation.metrics import save_metrics
from src.evaluation.reid_eval import score

CAMS = ["cam01", "cam02", "cam03", "cam04"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="transreid_s3_gt")
    ap.add_argument("--labels", help="assign_gt_ids CSV for predicted tracks; omit for gt tracks")
    args = ap.parse_args()

    # 1. All tracks of the run: camera, track id, embedding.
    parts = [(cam, *load_embeddings(ROOT / f"outputs/reid/{args.run}/{cam}.npz")) for cam in CAMS]
    t = pd.DataFrame([(cam, i) for cam, ids, _ in parts for i in ids], columns=["cam", "track_id"])
    emb = np.concatenate([e for _, _, e in parts])

    # 2. Label of each track: the corrected vehicle_id where the ReID split has one, else the Multi_CAM global_id.
    if args.labels:                                           # predicted tracks: labels from assign_gt_ids
        t = t.merge(pd.read_csv(ROOT / args.labels)[["cam", "track_id", "vehicle_id"]], how="left")
    else:                                                     # gt tracks: look the label up
        gid = pd.read_csv(ROOT / "outputs/matching/gt/global_ids.csv")
        vid = pd.read_csv(ROOT / "outputs/reid_split/gt/crops.csv")[["cam", "track_id", "vehicle_id"]].drop_duplicates()
        t = t.merge(gid, how="left").merge(vid, how="left")   # keeps the row order of emb
        t["vehicle_id"] = t.vehicle_id.fillna(t.global_id)
    no_label = t.vehicle_id.isna().values
    label = np.array(t.vehicle_id.fillna(-1).astype(int))
    label[no_label] = -1 - np.arange(no_label.sum())         # unique negative ids: match nothing
    cam = t.cam.values

    # 3. Score. Every track is a query; score() skips tracks whose vehicle is on no other camera.
    #    cross: gallery = tracks of the other cameras only (what cross-camera matching compares).
    #    contract: gallery = all tracks, same vehicle + same camera ignored (as the crop score; same-camera
    #              tracks of other vehicles stay in as distractors).
    out = {}
    for name in ["cross", "contract"]:
        res = score(emb, emb, label, cam, label, cam, cross_only=name == "cross")
        print(name, {k: round(float(v), 4) for k, v in res.items()})
        out.update({f"{name}_{k}": v for k, v in res.items()})
    out.update(tracks=len(t), unlabelled=int(no_label.sum()), vehicles_multicam=int((t.assign(l=label).groupby("l").cam.nunique() >= 2).sum()))
    print(save_metrics(out, f"reid_tracks_{args.run}").relative_to(ROOT))
