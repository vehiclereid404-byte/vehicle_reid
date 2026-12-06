"""ReID score: mAP and Rank-1/5/10 (protocol in docs/pipeline_contract.md, "ReID split").

    python -m src.evaluation.reid_eval --weights notebooks/4.1-sh-kaggle-reid-outputs/step3_best.pt --split val
    python -m src.evaluation.reid_eval --weights ... --split test --unlock-test     # locked: only once, at the end
"""
import argparse
import time

import numpy as np


def score(q_emb, g_emb, q_id, q_cam, g_id, g_cam, cross_only: bool = False) -> dict:
    """Each query ranks the gallery; gallery items with the query's id AND camera are ignored.

    cross_only: ignore every gallery item on the query's camera (only other cameras compete).
    Queries without a match in the gallery are skipped; "queries" counts the scored ones.
    """
    q_id, q_cam, g_id, g_cam = map(np.asarray, (q_id, q_cam, g_id, g_cam))
    sim = q_emb @ g_emb.T  # cosine similarity, the embeddings are L2-normalised
    aps, cmc = [], []
    for i in range(len(q_emb)):
        keep = (g_cam != q_cam[i]) if cross_only else ~((g_id == q_id[i]) & (g_cam == q_cam[i]))
        match = (g_id[keep] == q_id[i])[np.argsort(-sim[i, keep])]  # True where the right id is, best first
        if not match.any():
            continue
        ranks = np.flatnonzero(match) + 1
        aps.append((np.arange(1, len(ranks) + 1) / ranks).mean())
        cmc.append([match[:k].any() for k in (1, 5, 10)])
    cmc = np.mean(cmc, axis=0)
    return {"mAP": np.mean(aps), "rank1": cmc[0], "rank5": cmc[1], "rank10": cmc[2], "queries": len(aps)}


if __name__ == "__main__":
    # Keep the shared scoring function independent of the model's dependencies.
    import cv2
    import pandas as pd
    from src.common.config import ROOT
    from src.reid.transreid import TransReIDStep3

    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--unlock-test", action="store_true", help="required for --split test (only once, at the end)")
    args = ap.parse_args()
    if args.split == "test" and not args.unlock_test:
        raise SystemExit("The ReID test split is locked; pass --unlock-test only once every choice is final.")

    df = pd.read_csv(ROOT / "outputs/reid_split/gt/crops.csv")
    df = df[df.split == args.split]
    model = TransReIDStep3(args.weights)
    t0 = time.time()
    emb = model.embed([cv2.imread(str(ROOT / p)) for p in df.path])
    print(f"{len(df)} crops embedded on {model.device} in {time.time() - t0:.0f} s")

    q, g = (df.role == "query").values, (df.role == "gallery").values
    s = score(emb[q], emb[g], df.vehicle_id[q], df.cam[q], df.vehicle_id[g], df.cam[g])
    print({k: round(float(v), 4) for k, v in s.items()})
