"""Cross-camera (multi-camera) IDF1 of a matching run on GT TRACKS, ID measures of Ristani et al. 2016 over all cameras.

    python -m src.evaluation.mtmc_eval --run <run> --window val
    python -m src.evaluation.mtmc_eval --run <run> --window test --unlock-test     # only once, at the end

Scope: GT tracks only. The predicted global_ids.csv must cover gt track ids (outputs/tracks/gt); every predicted box
is then a gt box, so only identities can be wrong. It is NOT a scorer for predicted (e.g. ByteTrack) boxes: that needs a
per-frame box assignment to gt (IoU >= 0.5), unmatched predicted boxes as IDFP, and the parked filter and masks on
both sides. A predicted track that is not a gt track of the window raises an error.

Protocol:
- Scope: frames of the window, all 4 cameras. Gt = the gt track boxes in the window (outputs/tracks/gt), each with the
  global_id of its track (outputs/matching/gt/global_ids.csv; >= 10000 = single-camera vehicle). Tracks crossing the
  window edge are cut there. Masks/parked filter: SCT gt has no parked tracks and the masks keep 100% of gt rows
  (docs/pipeline_contract.md), so they change nothing here and are not applied.
- Predictions: each box of a predicted track gets the predicted global_id of its (cam, track_id).
  A gt track missing from global_ids.csv counts its boxes as IDFN (never silently dropped).
- IDTP = boxes on the best one-to-one assignment of gt ids to predicted ids (exact, Hungarian),
  IDFP = predicted boxes - IDTP, IDFN = gt boxes - IDTP,
  IDF1 = 2 IDTP / (2 IDTP + IDFP + IDFN), IDP = IDTP / (IDTP + IDFP), IDR = IDTP / (IDTP + IDFN).
  Leaving every track alone already scores high, because most vehicles are seen by one camera only
  (`singletons_IDF1` is reported for comparison).
- Also reported, named as what they are (not IDF1): cross-camera link precision/recall over track pairs on
  different cameras (a pair is a link if both tracks share a global id).
- Input checks: a duplicate (cam, track_id) in the prediction or in the gt ids, a duplicate (cam, frame, track_id) gt
  box or a missing predicted global_id raises an error, so no box is counted twice; the box count is checked after
  every join.
- Two gt label views, both reported (docs/pipeline_contract.md):
  - `global_id` (main): outputs/matching/gt/global_ids.csv as written by prepare;
  - `vehicle_id` (keys prefixed `fixed_`): the same with the identity fixes that are checked on the crops and applied by
    the ReID split (src/data/reid_split.py SAME_VEHICLE, TRACK_VEHICLE) but not yet by prepare. In the val window this
    moves cam03 track 526 from 644 (red dump truck) to 87 (the tan Kia Sorento, cam02 track 28). The gt file itself is
    not changed here.
- The test window is locked: it needs --unlock-test (also for callers of load_gt).
Writes reports/metrics/match_<run>_<window>.json and outputs/matching/<run>/errors.csv, errors_fixed_ids.csv
(false merges and missed links, with gt ids: evaluation only).
"""
import argparse
import itertools

import numpy as np
import pandas as pd

from src.common.config import ROOT, load_params
from src.common.io import GLOBAL_COLS, read_table
from src.evaluation.metrics import save_metrics

CAMS = ["cam01", "cam02", "cam03", "cam04"]
TEST_LOCKED = "The test window is locked; pass unlock_test / --unlock-test only once every choice is final (on val)."


def check_window(window: str, unlock_test: bool = False) -> None:
    """The single test-window guard of the matching stage (run.py, dev_sweep.py and this scorer use it)."""
    if window not in ("train", "val", "test"):
        raise ValueError(f"unknown window {window!r}")
    if window == "test" and not unlock_test:
        raise PermissionError(TEST_LOCKED)


def fixed_gt_ids(gt_ids: pd.DataFrame) -> pd.DataFrame:
    """gt ids with the ReID split's identity fixes (vehicle_id view); returns a copy, the input is not changed."""
    from src.data.reid_split import SAME_VEHICLE, TRACK_VEHICLE
    out = gt_ids.copy()
    out["global_id"] = out.global_id.replace(SAME_VEHICLE)
    for (cam, track), v in TRACK_VEHICLE.items():
        out.loc[(out.cam == cam) & (out.track_id == track), "global_id"] = v
    return out


def _no_duplicates(df: pd.DataFrame, keys: list[str], what: str) -> None:
    dup = df.duplicated(keys, keep=False)
    if dup.any():
        raise ValueError(f"{what}: {int(dup.sum())} rows with a duplicate {tuple(keys)}, e.g. "
                         f"{df.loc[dup, keys].head(3).to_dict('records')}")


def min_cost_assignment(cost: np.ndarray) -> list[tuple[int, int]]:
    """Exact minimum-cost assignment for an n x m matrix (Hungarian with potentials); returns (row, col) pairs."""
    cost = np.asarray(cost, dtype=float)
    transposed = cost.shape[0] > cost.shape[1]
    if transposed:
        cost = cost.T
    n, m = cost.shape
    u, v = np.zeros(n + 1), np.zeros(m + 1)
    p, way = np.zeros(m + 1, dtype=int), np.zeros(m + 1, dtype=int)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        minv, used = np.full(m + 1, np.inf), np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            free = ~used[1:]
            cur = cost[i0 - 1] - u[i0] - v[1:]
            better = free & (cur < minv[1:])
            minv[1:][better] = cur[better]
            way[1:][better] = j0
            masked = np.where(free, minv[1:], np.inf)
            j1 = int(np.argmin(masked)) + 1
            delta = masked[j1 - 1]
            u[p[used]] += delta
            v[used] -= delta
            minv[~used] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    pairs = [(p[j] - 1, j - 1) for j in range(1, m + 1) if p[j]]
    return sorted((c, r) for r, c in pairs) if transposed else sorted(pairs)


def id_scores(gt_ids, pred_ids, extra_pred_ids=()) -> dict:
    """Per-box gt ids and predicted ids (None/NaN = box without prediction); extra_pred_ids = predicted boxes with no gt."""
    gt = pd.Series(list(gt_ids), dtype=object)
    pred = pd.Series(list(pred_ids), dtype=object)
    have = pred.notna()
    c = pd.crosstab(gt[have], pred[have]) if have.any() else pd.DataFrame()
    idtp = 0
    if c.size:
        for r, k in min_cost_assignment(-c.to_numpy()):
            idtp += int(c.iat[r, k])
    n_gt, n_pred = len(gt), int(have.sum()) + len(extra_pred_ids)
    idfp, idfn = n_pred - idtp, n_gt - idtp
    return {"IDF1": 2 * idtp / (2 * idtp + idfp + idfn) if n_gt + n_pred else 1.0,
            "IDP": idtp / n_pred if n_pred else 0.0, "IDR": idtp / n_gt if n_gt else 0.0,
            "IDTP": idtp, "IDFP": idfp, "IDFN": idfn, "gt_boxes": n_gt, "pred_boxes": n_pred}


def cross_links(df: pd.DataFrame, col: str) -> set:
    """Unordered track pairs on different cameras that share `col`."""
    out = set()
    for _, g in df.groupby(col):
        keys = sorted(zip(g.cam, g.track_id))
        out |= {(a, b) for a, b in itertools.combinations(keys, 2) if a[0] != b[0]}
    return out


def score_matching(pred: pd.DataFrame, gt_tracks: dict[str, pd.DataFrame], gt_ids: pd.DataFrame,
                   first: int, last: int) -> tuple[dict, pd.DataFrame]:
    """pred: cam,track_id,global_id for gt tracks. Returns (metrics, errors)."""
    boxes = pd.concat([t.loc[t.frame.between(first, last), ["frame", "track_id"]].assign(cam=cam)
                       for cam, t in gt_tracks.items()], ignore_index=True)
    _no_duplicates(boxes, ["cam", "frame", "track_id"], "gt boxes")
    _no_duplicates(pred, ["cam", "track_id"], "prediction")
    _no_duplicates(gt_ids, ["cam", "track_id"], "gt ids")
    if pred.global_id.isna().any():
        raise ValueError("prediction: missing global_id (leave a track out instead, it then counts as missed)")
    tracks = boxes[["cam", "track_id"]].drop_duplicates()
    tracks = tracks.merge(gt_ids.rename(columns={"global_id": "gt_id"}), on=["cam", "track_id"], how="left")
    if tracks.gt_id.isna().any():
        raise ValueError("gt track without gt global id")
    tracks = tracks.merge(pred.rename(columns={"global_id": "pred_id"}), on=["cam", "track_id"], how="left")
    b = boxes.merge(tracks, on=["cam", "track_id"])
    if len(b) != len(boxes):
        raise AssertionError(f"box count changed in the join: {len(boxes)} -> {len(b)}")
    pred_extra = pred.merge(tracks[["cam", "track_id"]], how="left", indicator=True).query("_merge == 'left_only'")
    if len(pred_extra):
        raise ValueError(f"{len(pred_extra)} predicted tracks are not gt tracks of the window")
    m = id_scores(b.gt_id, b.pred_id)
    m["singletons_IDF1"] = id_scores(b.gt_id, b.cam + "/" + b.track_id.astype(str))["IDF1"]
    gl, pl = cross_links(tracks, "gt_id"), cross_links(tracks.dropna(subset=["pred_id"]), "pred_id")
    tp = gl & pl
    m.update(gt_tracks=len(tracks), predicted_tracks=int(tracks.pred_id.notna().sum()),
             missing_tracks=int(tracks.pred_id.isna().sum()),
             gt_ids=int(tracks.gt_id.nunique()), pred_ids=int(tracks.pred_id.nunique()),
             gt_multicam_ids=int((tracks.groupby("gt_id").cam.nunique() >= 2).sum()),
             pred_multicam_ids=int((tracks.dropna(subset=["pred_id"]).groupby("pred_id").cam.nunique() >= 2).sum()),
             gt_links=len(gl), pred_links=len(pl), correct_links=len(tp),
             link_precision=len(tp) / len(pl) if pl else 1.0, link_recall=len(tp) / len(gl) if gl else 1.0)
    gid = {(r.cam, r.track_id): r.gt_id for r in tracks.itertuples()}
    pid = {(r.cam, r.track_id): r.pred_id for r in tracks.itertuples()}
    errors = [{"error": "false_merge", "cam_a": a[0], "track_a": a[1], "cam_b": b_[0], "track_b": b_[1],
               "gt_id_a": gid[a], "gt_id_b": gid[b_], "pred_id_a": pid[a], "pred_id_b": pid[b_]} for a, b_ in sorted(pl - gl)]
    errors += [{"error": "missed_link", "cam_a": a[0], "track_a": a[1], "cam_b": b_[0], "track_b": b_[1],
                "gt_id_a": gid[a], "gt_id_b": gid[b_], "pred_id_a": pid[a], "pred_id_b": pid[b_]} for a, b_ in sorted(gl - pl)]
    return m, pd.DataFrame(errors, columns=["error", "cam_a", "track_a", "cam_b", "track_b",
                                            "gt_id_a", "gt_id_b", "pred_id_a", "pred_id_b"])


def score_both(pred, gt_tracks, gt_ids, first, last, out_dir) -> tuple[dict, pd.DataFrame]:
    """Main score (prepare's global ids) plus the `fixed_` vehicle_id view; writes errors.csv and errors_fixed_ids.csv."""
    metrics, errors = score_matching(pred, gt_tracks, gt_ids, first, last)
    fixed, errors_fixed = score_matching(pred, gt_tracks, fixed_gt_ids(gt_ids), first, last)
    metrics.update({f"fixed_{k}": v for k, v in fixed.items() if k not in ("gt_boxes", "pred_boxes", "gt_tracks",
                                                                           "predicted_tracks", "missing_tracks")})
    out_dir.mkdir(parents=True, exist_ok=True)
    errors.to_csv(out_dir / "errors.csv", index=False)
    errors_fixed.to_csv(out_dir / "errors_fixed_ids.csv", index=False)
    return metrics, errors


def load_gt(window: str, unlock_test: bool = False):
    check_window(window, unlock_test)
    first, last = load_params()["det_split"]["windows"][window]
    tracks = {cam: pd.read_csv(ROOT / f"outputs/tracks/gt/{cam}.csv") for cam in CAMS}
    return tracks, pd.read_csv(ROOT / "outputs/matching/gt/global_ids.csv"), first, last


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--window", choices=["val", "test"], default="val")
    ap.add_argument("--unlock-test", action="store_true", help="required for --window test")
    args = ap.parse_args()
    try:
        gt_tracks, gt_ids, first, last = load_gt(args.window, args.unlock_test)
    except PermissionError as e:
        raise SystemExit(str(e))
    pred = read_table(ROOT / f"outputs/matching/{args.run}/global_ids.csv", GLOBAL_COLS)
    metrics, errors = score_both(pred, gt_tracks, gt_ids, first, last, ROOT / f"outputs/matching/{args.run}")
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()})
    print(save_metrics(metrics, f"match_{args.run}_{args.window}").relative_to(ROOT))
