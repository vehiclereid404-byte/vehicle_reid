"""Matching stage: per-camera tracks + track embeddings -> outputs/matching/<run>/global_ids.csv, then the score.

    python -m src.matching.run                                   # params.yaml `matching`
    python -m src.matching.run --run dev_x --set sim_threshold=0.8 --set use_time=false

Reads outputs/tracks/<input>/<cam>.csv and outputs/reid/<reid>/<cam>.npz, keeps the rows of the window
(tracks crossing its edge are cut there), builds the matcher from params (src.common.config.build) and writes:
- outputs/matching/<run>/global_ids.csv: cam,track_id,global_id, one row per track of the window, tracks without an
  embedding included (as their own global id);
- outputs/matching/<run>/decisions.csv: the matcher's pair decisions, if it keeps them (`decisions` attribute);
- reports/metrics/match_<run>_<window>.json and outputs/matching/<run>/errors.csv, errors_fixed_ids.csv via
  src.evaluation.mtmc_eval (gt tracks only).
The test window is locked inside run() (src.evaluation.mtmc_eval.check_window): it needs unlock_test=True / --unlock-test.
"""
import argparse

import pandas as pd
import yaml

from src.common.config import ROOT, build, load_params
from src.common.io import GLOBAL_COLS, TRACK_COLS, load_embeddings, read_table, write_table
from src.evaluation.mtmc_eval import check_window

CAMS = ["cam01", "cam02", "cam03", "cam04"]


def run(run_name: str, spec: dict, tracks_run: str, reid_run: str, window: str, score: bool = True,
        unlock_test: bool = False):
    check_window(window, unlock_test)
    first, last = load_params()["det_split"]["windows"][window]
    tracks = {}
    for cam in CAMS:
        t = read_table(ROOT / f"outputs/tracks/{tracks_run}/{cam}.csv", TRACK_COLS)
        tracks[cam] = t[t.frame.between(first, last)].reset_index(drop=True)
    embeddings = {cam: load_embeddings(ROOT / f"outputs/reid/{reid_run}/{cam}.npz") for cam in CAMS}
    matcher = build(spec)
    pred = matcher.match(tracks, embeddings)
    out = ROOT / "outputs/matching" / run_name
    write_table(pred, out / "global_ids.csv", GLOBAL_COLS)
    decisions = getattr(matcher, "decisions", None)
    if decisions is not None:
        decisions.to_csv(out / "decisions.csv", index=False)
    result = {"tracks": len(pred), "global_ids": int(pred.global_id.nunique())}
    if score and tracks_run == "gt":
        from src.evaluation.mtmc_eval import load_gt, score_both
        from src.evaluation.metrics import save_metrics
        gt_tracks, gt_ids, f, l = load_gt(window, unlock_test)
        metrics, _ = score_both(pred, gt_tracks, gt_ids, f, l, out)
        save_metrics(metrics, f"match_{run_name}_{window}")
        result.update(metrics)
    return result, pred, decisions


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="default: params matching.run")
    ap.add_argument("--set", action="append", default=[], help="override a matcher arg, key=value (YAML value)")
    ap.add_argument("--unlock-test", action="store_true")
    args = ap.parse_args()
    p = load_params()["matching"]
    spec = {"class": p["model"]["class"], "args": dict(p["model"].get("args") or {})}
    for kv in args.set:
        k, v = kv.split("=", 1)
        spec["args"][k] = yaml.safe_load(v)
    try:
        result, _, _ = run(args.run or p["run"], spec, p["input"], p["reid"], p["window"], unlock_test=args.unlock_test)
    except PermissionError as e:
        raise SystemExit(str(e))
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in result.items()})
