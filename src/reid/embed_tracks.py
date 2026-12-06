"""One embedding per track: embed the crops of a crop index, average them per track, L2-normalise.

    # TransReID on the test-window video crops of cut_track_crops (the defaults, as before; test is locked):
    python -m src.reid.embed_tracks --weights notebooks/4.1-sh-kaggle-reid-outputs/step3_best.pt --unlock-test

    # OSNet on the val-window gt tracks of subset_track_crops, CPU, 2 threads, 4 crops per batch:
    python -m src.reid.embed_tracks --model src.reid.osnet:OSNet \\
        --weights models/reid/osnet/mac_epoch1_resume_01/best.pt \\
        --index data/interim/track_crops_subset/index.csv --run osnet_x025_e1_val \\
        --batch 4 --device cpu --threads 2

Index schema (cut_track_crops / subset_track_crops): tracks,cam,track_id,frame,w,h,path.
Writes outputs/reid/<run>_<tracks>/<cam>.npz (track_id, emb), one file per set of tracks and camera
(docs/pipeline_contract.md). Only tracks with crops in the index get an embedding.
Images are read and embedded in chunks, so memory does not grow with the number of crops.
Test window lock: an index with any selected crop in the det_split test window is refused without --unlock-test.
"""
import argparse
import time

import cv2
import numpy as np
import pandas as pd

from src.common.config import ROOT, build, load_params
from src.common.io import save_embeddings

READ_CHUNK = 64   # images held in memory at once; the model batches inside each chunk


def track_means(track_ids: np.ndarray, emb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Crop embeddings (N, D) with their track ids (N,) -> sorted unique ids (T,), unit-length means (T, D)."""
    track_ids = np.asarray(track_ids)
    ids = np.unique(track_ids)
    mean = np.stack([emb[track_ids == t].mean(0) for t in ids]).astype(np.float32)
    norms = np.linalg.norm(mean, axis=1, keepdims=True)
    if not np.isfinite(mean).all() or (norms <= 1e-12).any():
        raise ValueError("Track mean embedding is not finite or has zero length")
    return ids, mean / norms


def select_crops(ix: pd.DataFrame, tracks: str | None = None, limit_tracks: int | None = None) -> pd.DataFrame:
    """Rows of a crop index: one set of tracks, optionally only the first N track ids per set and camera."""
    if tracks:
        ix = ix[ix.tracks == tracks]
    if limit_tracks:
        keep = ix.groupby(["tracks", "cam"]).track_id.transform(lambda s: s.isin(np.sort(s.unique())[:limit_tracks]))
        ix = ix[keep]
    return ix.reset_index(drop=True)


def embed_paths(model, paths, chunk: int = READ_CHUNK) -> np.ndarray:
    """Repo-relative image paths -> (N, D) crop embeddings, reading at most `chunk` images at a time."""
    out = []
    for start in range(0, len(paths), chunk):
        crops = []
        for p in paths[start:start + chunk]:
            img = cv2.imread(str(ROOT / p))
            if img is None:
                raise FileNotFoundError(f"Cannot read crop {p}")
            crops.append(img)
        out.append(model.embed(crops))
    return np.concatenate(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--model", default="src.reid.transreid:TransReIDStep3", help="ReIDModel class, module:Class")
    ap.add_argument("--index", default="data/interim/track_crops/index.csv", help="crop index, repo-relative")
    ap.add_argument("--run", default="transreid_s3", help="outputs/reid/<run>_<tracks>/")
    ap.add_argument("--tracks", help="only this set of tracks of the index, e.g. gt")
    ap.add_argument("--limit-tracks", type=int, help="small check: only the first N track ids per set and camera")
    ap.add_argument("--batch", type=int, help="model batch size (model default if omitted)")
    ap.add_argument("--device", help="cpu, cuda or mps (model default if omitted)")
    ap.add_argument("--threads", type=int, help="torch CPU threads")
    ap.add_argument("--unlock-test", action="store_true", help="allow crops of the test window (only once, at the end)")
    args = ap.parse_args()

    if args.threads:
        import torch
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)

    # 1. The crops to embed.
    ix = select_crops(pd.read_csv(ROOT / args.index), args.tracks, args.limit_tracks)
    if ix.empty:
        raise SystemExit("No crops selected")
    t_first, t_last = load_params()["det_split"]["windows"]["test"]
    n_test = int(ix.frame.between(t_first, t_last).sum())
    if n_test and not args.unlock_test:
        raise SystemExit(f"{n_test} selected crops are in the test window (frames {t_first}-{t_last}), which is locked; "
                         "pass --unlock-test only once every choice is final.")

    # 2. Embed every crop once: (N crops, D), each row L2-normalised by the model.
    extra = {k: v for k, v in {"batch": args.batch, "device": args.device}.items() if v is not None}
    model = build({"class": args.model, "args": {"weights": args.weights, **extra}})
    t0 = time.time()
    emb = embed_paths(model, list(ix.path))
    print(f"{len(ix)} crops embedded on {getattr(model, 'device', '?')} in {time.time() - t0:.0f} s, dim {emb.shape[1]}")

    # 3. Per set of tracks and camera: average the crop embeddings of each track, normalise to length 1 again.
    for (tracks, cam), crops in ix.groupby(["tracks", "cam"]):
        ids, mean = track_means(crops.track_id.to_numpy(), emb[crops.index])
        path = ROOT / f"outputs/reid/{args.run}_{tracks}/{cam}.npz"
        save_embeddings(path, ids, mean)
        print(f"{path.relative_to(ROOT)}: {len(ids)} tracks from {len(crops)} crops")
