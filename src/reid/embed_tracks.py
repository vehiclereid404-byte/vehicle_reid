"""One embedding per track: embed the crops from cut_track_crops, average them per track, L2-normalise.

    python -m src.reid.embed_tracks --weights notebooks/4.1-sh-kaggle-reid-outputs/step3_best.pt

Writes outputs/reid/transreid_s3_<tracks>/<cam>.npz (track_id, emb), one file per set of tracks and camera.
Only tracks with crops, i.e. tracks inside the test window, get an embedding.
"""
import argparse
import time

import cv2
import numpy as np
import pandas as pd

from src.common.config import ROOT
from src.common.io import save_embeddings
from src.reid.transreid import TransReIDStep3

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--run", default="transreid_s3", help="outputs/reid/<run>_<tracks>/")
    args = ap.parse_args()

    # 1. Embed every crop once: (N crops, 768), each row L2-normalised.
    ix = pd.read_csv(ROOT / "data/interim/track_crops/index.csv")
    model = TransReIDStep3(args.weights)
    t0 = time.time()
    emb = model.embed([cv2.imread(str(ROOT / p)) for p in ix.path])
    print(f"{len(ix)} crops embedded on {model.device} in {time.time() - t0:.0f} s")

    # 2. Per set of tracks and camera: average the crop embeddings of each track, normalise to length 1 again.
    for (tracks, cam), crops in ix.groupby(["tracks", "cam"]):
        ids = np.sort(crops.track_id.unique())
        mean = np.stack([emb[crops.index[crops.track_id == t]].mean(0) for t in ids])
        mean /= np.linalg.norm(mean, axis=1, keepdims=True)
        path = ROOT / f"outputs/reid/{args.run}_{tracks}/{cam}.npz"
        save_embeddings(path, ids, mean)
        print(f"{path.relative_to(ROOT)}: {len(ids)} tracks")
