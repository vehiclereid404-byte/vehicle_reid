"""Read the four-row sample CSV, show crops, and run CPU inference without training."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps
import torch

from src.reid.osnet import OSNet

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = ROOT / "data/interim/osnet_smoke/samples.csv"
WEIGHTS = ROOT / "models/reid/osnet_smoke/osnet_x0_25_imagenet.pth"
CHECKPOINT_SHA256 = "f54941a66bad4ddd07f2907f498c810ce639ce7a1abeaf2a151f8da118d84693"
OUT = ROOT / "outputs/osnet_smoke"


def load_samples(csv_path: Path):
    # This command deliberately accepts only a small inspection manifest.
    df = pd.read_csv(csv_path, nrows=9)
    required = {"path", "file_id", "cam", "frame", "purpose"}
    if not required.issubset(df.columns):
        raise ValueError("Expected a smoke samples.csv from src.reid.prepare_smoke.")
    if not 1 <= len(df) <= 8 or not df.purpose.eq("smoke_only").all():
        raise ValueError("Use 1..8 smoke-only rows; this command does not evaluate a dataset split.")
    crops = []
    for path in df.path:
        p = ROOT / path
        with Image.open(p) as img:
            rgb = np.asarray(img.convert("RGB"))
            crops.append(rgb[:, :, ::-1].copy())  # shared ReIDModel input is BGR
    return df, crops


def preview(df: pd.DataFrame, crops: list[np.ndarray], dest: Path):
    sheet = Image.new("RGB", (640, 230 * ((len(crops) + 1) // 2)), "#f4f4f4")
    draw = ImageDraw.Draw(sheet)
    for i, (row, bgr) in enumerate(zip(df.itertuples(), crops)):
        x, y = (i % 2) * 320, (i // 2) * 230
        # Preview preserves aspect ratio; inference uses the specified 256 x 128.
        img = ImageOps.contain(Image.fromarray(bgr[:, :, ::-1]), (300, 180))
        sheet.paste(img, (x + (320 - img.width) // 2, y + 10))
        draw.text((x + 10, y + 195), f"file_id={row.file_id}  {row.cam}  frame={row.frame}", fill="black")
    sheet.save(dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    args = ap.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    df, crops = load_samples(args.csv)
    print(df[["file_id", "cam", "frame", "path"]].to_string(index=False), flush=True)
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("Checkpoint checksum differs from the official ImageNet weights.")
    model = OSNet(WEIGHTS, batch=2)
    start = time.perf_counter()
    emb = model.embed(crops)
    elapsed = time.perf_counter() - start
    if emb.shape != (len(df), 512) or not np.isfinite(emb).all():
        raise AssertionError("Invalid embeddings")
    if not np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-5):
        raise AssertionError("Embeddings are not normalised")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mib = peak / (1024 ** 2 if sys.platform == "darwin" else 1024)
    report = {
        "model": "osnet_x0_25", "weights": "ImageNet (not trained on RoundaboutHD)",
        "checkpoint_sha256": CHECKPOINT_SHA256, "device": "cpu", "cpu_threads": 2,
        "batch_size": 2, "input_width": 256, "input_height": 128,
        "images": len(df), "embedding_shape": list(emb.shape),
        "inference_seconds": round(elapsed, 3), "process_peak_memory_mib": round(peak_mib, 1),
        "torch_version": torch.__version__, "python_version": sys.version.split()[0],
        "training": False, "quality_metrics": None,
        "note": "Technical smoke check only. No corrected vehicle labels, retrieval score, or matching."
    }
    OUT.mkdir(parents=True, exist_ok=True)
    preview(df, crops, OUT / "preview.jpg")
    # Crop embeddings, not the pipeline's per-track NPZ contract.
    np.savez(OUT / "crop_embeddings.npz", path=df.path.to_numpy(dtype=str), emb=emb)
    df.to_csv(OUT / "samples.csv", index=False)
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"Preview: {OUT / 'preview.jpg'}")


if __name__ == "__main__":
    main()
