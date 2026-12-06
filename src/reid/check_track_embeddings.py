"""Check track embeddings outputs/reid/<run>/<cam>.npz against the crop index they were made from.

    python -m src.reid.check_track_embeddings --run osnet_x025_e1_val_gt \\
        --index data/interim/track_crops_subset/index.csv --tracks gt \\
        --model src.reid.osnet:OSNet --weights models/reid/osnet/mac_epoch1_resume_01/best.pt

Checks, per camera:
1. Schema (docs/pipeline_contract.md): exactly track_id (N,) integer, unique, and emb (N, D) float32.
2. Track ids == the index's track ids of that camera (after the same --limit-tracks) (every track with crops has one embedding, no extra).
3. Every embedding is finite and has length 1.
4. ID chain: each index crop of the spot-checked tracks sits on the box with the same cam/frame/track_id in
   outputs/tracks/<tracks>/<cam>.csv (size equal, within 1 px, to the box cut as int() and clipped to the 3840x2160
   image, the rule of cut_track_crops and of the ReID subset).
5. Aggregation: the spot-checked tracks are recomputed from their crops (embed, mean, normalise) and compared.
6. Save/load round trip through src.common.io gives identical arrays.
Writes reports/metrics/reid_embed_check_<run>.json; exits non-zero if a check fails. Uses no identity labels.
"""
import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config import ROOT, build
from src.common.io import load_embeddings, save_embeddings
from src.evaluation.metrics import save_metrics
from src.reid.embed_tracks import embed_paths, select_crops, track_means

NORM_TOL = 1e-5
RECOMPUTE_TOL = 1e-5

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="outputs/reid/<run>/")
    ap.add_argument("--index", required=True)
    ap.add_argument("--tracks", default="gt")
    ap.add_argument("--model", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--limit-tracks", type=int, help="the same value the embedding run used, if any")
    ap.add_argument("--spot", type=int, default=2, help="tracks per camera recomputed from their crops")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    import torch
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    ix = select_crops(pd.read_csv(ROOT / args.index), args.tracks, args.limit_tracks)
    model = build({"class": args.model, "args": {"weights": args.weights, "batch": 4, "device": "cpu"}})
    rng = np.random.default_rng(0)
    report, failures = {"run": args.run, "index": args.index, "cameras": {}}, []
    for npz in sorted((ROOT / "outputs/reid" / args.run).glob("*.npz")):
        cam = npz.stem
        with np.load(npz) as data:
            keys = sorted(data.files)
        ids, emb = load_embeddings(npz)
        expected = np.sort(ix.loc[ix.cam == cam, "track_id"].unique())
        cam_ix = ix[ix.cam == cam]
        norms = np.linalg.norm(emb, axis=1)
        c = {"tracks": int(len(ids)), "dim": int(emb.shape[1]) if emb.ndim == 2 else None,
             "keys_ok": keys == ["emb", "track_id"],
             "dtype_ok": emb.dtype == np.float32 and np.issubdtype(ids.dtype, np.integer),
             "shape_ok": ids.ndim == 1 and emb.ndim == 2 and len(ids) == len(emb),
             "ids_unique": len(np.unique(ids)) == len(ids),
             "ids_match_index": bool(np.array_equal(np.sort(ids), expected)),
             "finite": bool(np.isfinite(emb).all()),
             "max_norm_error": float(np.abs(norms - 1).max())}

        # 4. ID chain for spot-checked tracks: index crop -> track box with the same cam/frame/track_id.
        spot = rng.choice(ids, size=min(args.spot, len(ids)), replace=False)
        tb = pd.read_csv(ROOT / f"outputs/tracks/{args.tracks}/{cam}.csv").drop_duplicates(["frame", "track_id"])
        tb = tb.assign(w_box=np.minimum((tb.x + tb.w).astype(int), 3840) - np.maximum(tb.x.astype(int), 0),
                       h_box=np.minimum((tb.y + tb.h).astype(int), 2160) - np.maximum(tb.y.astype(int), 0))
        s = cam_ix[cam_ix.track_id.isin(spot)].merge(tb[["frame", "track_id", "w_box", "h_box"]],
                                                       on=["frame", "track_id"], how="left")
        c["spot_tracks"] = [int(t) for t in spot]
        c["spot_crops"] = int(len(s))
        c["spot_crops_on_track_box"] = bool(s.w_box.notna().all() and ((s.w - s.w_box).abs() <= 1).all()
                                            and ((s.h - s.h_box).abs() <= 1).all())

        # 5. Aggregation: recompute the spot tracks from their crops.
        sub = cam_ix[cam_ix.track_id.isin(spot)]
        rid, remb = track_means(sub.track_id.to_numpy(), embed_paths(model, list(sub.path)))
        saved = emb[np.searchsorted(ids, rid)] if np.all(np.diff(ids) > 0) else np.stack([emb[ids == t][0] for t in rid])
        c["spot_max_abs_diff"] = float(np.abs(saved - remb).max())
        c["spot_crops_per_track"] = {int(t): int(n) for t, n in sub.groupby("track_id").size().items()}

        # 6. Round trip.
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / f"{cam}.npz"
            save_embeddings(p, ids, emb)
            i2, e2 = load_embeddings(p)
        c["roundtrip_identical"] = bool(np.array_equal(i2, ids) and np.array_equal(e2, emb))

        ok = (c["keys_ok"] and c["dtype_ok"] and c["shape_ok"] and c["ids_unique"] and c["ids_match_index"]
              and c["finite"] and c["max_norm_error"] < NORM_TOL and c["spot_crops_on_track_box"]
              and c["spot_max_abs_diff"] < RECOMPUTE_TOL and c["roundtrip_identical"])
        c["ok"] = bool(ok)
        if not ok:
            failures.append(cam)
        report["cameras"][cam] = c
        print(cam, {k: v for k, v in c.items() if k != "spot_crops_per_track"})
    if not report["cameras"]:
        raise SystemExit(f"No npz files under outputs/reid/{args.run}")
    report["all_ok"] = not failures
    print(save_metrics(report, f"reid_embed_check_{args.run}").relative_to(ROOT), "all_ok =", report["all_ok"])
    if failures:
        raise SystemExit(f"Checks failed for {failures}")
