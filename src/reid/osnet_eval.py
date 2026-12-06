"""Stream crops through OSNet and use the unchanged shared ReID scorer."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch

from src.evaluation.reid_eval import score
from src.reid.osnet import OSNet

ROOT = Path(__file__).resolve().parents[2]


def read_bgr(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))[:, :, ::-1].copy()


def evaluate(model: OSNet, rows: pd.DataFrame, root: Path = ROOT) -> dict:
    rows = rows.reset_index(drop=True)
    if rows.empty or not rows.role.isin(["query", "gallery"]).all():
        raise ValueError("Evaluation requires query/gallery rows only.")
    q, g = rows.role.eq("query").to_numpy(), rows.role.eq("gallery").to_numpy()
    if not q.any() or not g.any():
        raise ValueError("Both query and gallery images are required.")
    gallery_cameras = rows[g].groupby("vehicle_id").cam.agg(set)
    if any(not (gallery_cameras.get(r.vehicle_id, set()) - {r.cam}) for r in rows[q].itertuples()):
        raise ValueError("Every query must have a cross-camera gallery match.")
    model.net.eval()
    batches = []
    for start in range(0, len(rows), model.batch):
        crops = [read_bgr(root / p) for p in rows.path.iloc[start:start + model.batch]]
        batches.append(model.embed(crops))
    emb = np.concatenate(batches)
    result = score(emb[q], emb[g], rows.vehicle_id[q], rows.cam[q], rows.vehicle_id[g], rows.cam[g])
    if result["queries"] != int(q.sum()) or not all(np.isfinite(v) for v in result.values()):
        raise ValueError("Invalid evaluation: a query has no eligible match or scores are not finite.")
    return {k: int(v) if k == "queries" else float(v) for k, v in result.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--csv", type=Path, default=ROOT / "outputs/reid_split/gt/crops.csv")
    ap.add_argument("--data-root", type=Path, default=ROOT)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--unlock-test", action="store_true", help="required for --split test (only once, at the end)")
    args = ap.parse_args()
    if args.split == "test" and not args.unlock_test:
        raise SystemExit("The ReID test split is locked; pass --unlock-test only once every choice is final.")
    if args.output.exists():
        raise SystemExit("Output already exists; choose a new report path.")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    df = pd.read_csv(args.csv)
    model = OSNet(args.weights, batch=args.batch, device=args.device)
    result = evaluate(model, df[df.split == args.split], args.data_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
