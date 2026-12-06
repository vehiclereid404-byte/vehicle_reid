"""One or five queries versus 24 gallery images on CPU. Train split only; no training.

This is an illustrative retrieval example, not a validation/test benchmark or
a cross-camera track matcher. Image selection is fixed before model inference.
"""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps
import torch

from src.reid.osnet import OSNet
from src.reid.smoke_osnet import CHECKPOINT_SHA256, ROOT, WEIGHTS

OUT = ROOT / "outputs/osnet_retrieval_preview"
SEED = 42


def select_images(df: pd.DataFrame, queries: int = 1) -> pd.DataFrame:
    if queries not in (1, 5):
        raise ValueError("This small preview supports only 1 or 5 queries.")
    # One representative per vehicle/camera, chosen halfway through its crops.
    train = df[df.split == "train"].sort_values(["vehicle_id", "cam", "frame"])
    rows = [g.iloc[len(g) // 2] for _, g in train.groupby(["vehicle_id", "cam"], sort=True)]
    representatives = pd.DataFrame(rows)
    source = representatives[representatives.cam == "cam01"].set_index("vehicle_id", drop=False)
    target = representatives[representatives.cam == "cam02"].set_index("vehicle_id", drop=False)
    eligible = sorted(set(source.index) & set(target.index))
    if not eligible or len(target) < 24:
        raise ValueError("Need a shared train vehicle and 24 train identities on cam02.")
    rng = np.random.default_rng(SEED)
    identity = int(rng.choice(eligible))
    distractors = rng.choice(sorted(set(target.index) - {identity}), size=23, replace=False)
    ids = rng.permutation([identity, *distractors])
    query_ids = [identity]
    if queries == 5:
        eligible_extra = sorted((set(ids) & set(source.index)) - {identity})
        if len(eligible_extra) < 4:
            raise ValueError("The fixed gallery has too few additional cross-camera matches.")
        query_ids.extend(rng.choice(eligible_extra, size=4, replace=False).tolist())
    query = source.loc[query_ids].assign(preview_role="query")
    gallery = target.loc[ids].assign(preview_role="gallery")
    selected = pd.concat([query, gallery], ignore_index=True)
    if len(selected) != 24 + queries or not selected.split.eq("train").all() or not selected.path.is_unique:
        raise ValueError("Unexpected sample selection")
    return selected


def read_bgr(path: str) -> np.ndarray:
    with Image.open(ROOT / path) as im:
        return np.asarray(im.convert("RGB"))[:, :, ::-1].copy()


def draw_preview(query, ranked: pd.DataFrame, destination: Path):
    canvas = Image.new("RGB", (1320, 660), "#f4f6f8")
    draw = ImageDraw.Draw(canvas)
    font_path = Path("/System/Library/Fonts/Supplemental/Arial.ttf")
    def font(size):
        return ImageFont.truetype(str(font_path), size) if font_path.exists() else ImageFont.load_default(size=size)
    heading, text = font(26), font(18)
    draw.text((24, 16), "OSNet: one query, 24 vehicles on another camera", fill="#17212b", font=heading)
    draw.text((24, 51), "ImageNet weights | Training images only | No training | Fixed sample, seed 42", fill="#44515e", font=text)

    def card(row, x, y, title, detail, color, width=240):
        draw.rounded_rectangle((x, y, x + width, y + 230), radius=8, fill="white", outline=color, width=3)
        draw.text((x + 12, y + 10), title, fill=color, font=text)
        with Image.open(ROOT / row.path) as im:
            thumb = ImageOps.contain(im.convert("RGB"), (width - 20, 140))
            canvas.paste(thumb, (x + (width - thumb.width) // 2, y + 40 + (140 - thumb.height) // 2))
        draw.text((x + 12, y + 186), f"Vehicle {row.vehicle_id} | {row.cam}", fill="#17212b", font=text)
        draw.text((x + 12, y + 208), detail, fill="#44515e", font=text)

    correct = ranked[ranked.same_vehicle].iloc[0]
    card(query, 24, 90, "QUERY", "Find this vehicle on cam02", "#2563a6")
    card(correct, 288, 90, "GROUND TRUTH MATCH", f"Model rank: {correct['rank']} of 24", "#157344")
    draw.text((560, 116), f"The correct vehicle is ranked #{correct['rank']}.", fill="#17212b", font=heading)
    draw.text((560, 162), "The ground-truth label is used only to check the result.", fill="#44515e", font=text)
    draw.text((560, 194), "Ranking uses image embeddings and cosine similarity.", fill="#44515e", font=text)
    draw.text((560, 226), "Similarity is not a probability that two cars are the same.", fill="#44515e", font=text)
    draw.text((24, 344), "TOP 5 RESULTS — highest similarity first", fill="#17212b", font=heading)
    for i, row in enumerate(ranked.head(5).itertuples()):
        status = "MATCH" if row.same_vehicle else "DIFFERENT"
        card(row, 24 + i * 260, 390, f"#{row.rank}  {status}", f"Cosine similarity: {row.similarity:.3f}",
             "#157344" if row.same_vehicle else "#ae3f3f")
    draw.text((24, 634), "Illustration only: this small, selected gallery is not a ReID benchmark or a global-ID assignment.", fill="#44515e", font=text)
    canvas.save(destination)


def draw_overview(examples: list, destination: Path):
    canvas = Image.new("RGB", (960, 120 + 205 * len(examples)), "#f4f6f8")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=18)
    draw.text((20, 15), "OSNet: five fixed examples, same gallery of 24 vehicles", fill="#17212b", font=font)
    draw.text((20, 44), "ImageNet weights | Train images only | No training | Illustrative results", fill="#44515e", font=font)
    for col, label in enumerate(["QUERY - cam01", "MODEL'S FIRST CHOICE - cam02", "ACTUAL MATCH - cam02"]):
        draw.text((20 + col * 315, 83), label, fill="#17212b", font=font)
    for i, (query, ranked) in enumerate(examples):
        correct = ranked[ranked.same_vehicle].iloc[0]
        best = ranked.iloc[0]
        colors = ["#2563a6", "#157344" if best.same_vehicle else "#ae3f3f", "#157344"]
        details = ["Search image", "Correct" if best.same_vehicle else "Wrong vehicle",
                   f"Model rank: {correct['rank']} / 24"]
        for col, (row, color, detail) in enumerate(zip([query, best, correct], colors, details)):
            x, y = 20 + col * 315, 115 + i * 205
            draw.rectangle((x, y, x + 290, y + 190), fill="white", outline=color, width=3)
            with Image.open(ROOT / row.path) as im:
                thumb = ImageOps.contain(im.convert("RGB"), (270, 130))
                canvas.paste(thumb, (x + (290 - thumb.width) // 2, y + 8 + (130 - thumb.height) // 2))
            draw.text((x + 10, y + 143), f"Vehicle {row.vehicle_id}", fill="#17212b", font=font)
            draw.text((x + 10, y + 166), detail, fill=color, font=font)
    canvas.save(destination)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--queries", type=int, choices=[1, 5], default=1)
    args = ap.parse_args()
    out = OUT if args.queries == 1 else OUT / "five_queries"
    start = time.perf_counter()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    df = pd.read_csv(ROOT / "outputs/reid_split/gt/crops.csv")
    selected = select_images(df, queries=args.queries)
    del df
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("Unexpected checkpoint checksum")
    model = OSNet(WEIGHTS, batch=2)
    print(f"CPU only | 2 threads | batch size 2 | {len(selected)} images | no training", flush=True)
    embeddings = []
    inference_seconds = 0.0
    for offset in range(0, len(selected), 2):
        crops = [read_bgr(p) for p in selected.path.iloc[offset:offset + 2]]
        t0 = time.perf_counter()
        embeddings.append(model.embed(crops))
        inference_seconds += time.perf_counter() - t0
    emb = np.concatenate(embeddings)
    if emb.shape != (len(selected), 512) or not np.isfinite(emb).all():
        raise ValueError("Invalid embeddings")
    if not np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-5):
        raise ValueError("Embeddings are not normalised")
    out.mkdir(parents=True, exist_ok=True)
    selected.to_csv(out / "selected_images.csv", index=False)
    examples, summaries = [], []
    for index in range(args.queries):
        query = selected.iloc[index]
        ranked = selected.iloc[args.queries:].copy()
        ranked["similarity"] = emb[args.queries:] @ emb[index]
        ranked["same_vehicle"] = ranked.vehicle_id.eq(query.vehicle_id)
        ranked = ranked.sort_values("similarity", ascending=False, kind="stable").reset_index(drop=True)
        ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))
        if ranked.same_vehicle.sum() != 1 or ranked.cam.eq(query.cam).any():
            raise ValueError("Gallery must contain one true match and only another camera")
        prefix = "" if args.queries == 1 else f"query_{int(query.vehicle_id)}_"
        ranked.to_csv(out / f"{prefix}ranked_gallery.csv", index=False)
        draw_preview(query, ranked, out / f"{prefix}retrieval.jpg")
        examples.append((query, ranked))
        summaries.append({"query_vehicle_id": int(query.vehicle_id),
                          "first_choice_vehicle_id": int(ranked.iloc[0].vehicle_id),
                          "correct_match_rank": int(ranked.loc[ranked.same_vehicle, "rank"].iloc[0])})
    if args.queries == 5:
        draw_overview(examples, out / "overview.jpg")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report = {
        "model": "osnet_x0_25", "weights": "ImageNet; no RoundaboutHD fine-tuning",
        "checkpoint_sha256": CHECKPOINT_SHA256, "seed": SEED, "split": "train",
        "device": "cpu", "cpu_threads": 2, "batch_size": 2, "images": len(selected),
        "gallery_vehicles": 24, "queries": args.queries, "examples": summaries,
        "query_camera": "cam01", "gallery_camera": "cam02",
        "correct_first_choices": sum(s["correct_match_rank"] == 1 for s in summaries),
        "correct_in_top5": sum(s["correct_match_rank"] <= 5 for s in summaries),
        "inference_seconds": round(inference_seconds, 3),
        "total_seconds_excluding_imports": round(time.perf_counter() - start, 3),
        "process_peak_memory_mib": round(peak / (1024**2 if sys.platform == "darwin" else 1024), 1),
        "training": False, "benchmark_metrics": None,
        "note": "Fixed illustrative queries with guaranteed positives. Not a validation/test score."
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(pd.DataFrame(summaries).to_string(index=False))
    print(json.dumps(report, indent=2))
    print(f"Results: {out}")


if __name__ == "__main__":
    main()
