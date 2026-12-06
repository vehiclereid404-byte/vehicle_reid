"""One disposable OSNet training step on CPU, with memory/time watchdogs.

Four train images: two vehicles, two cameras per vehicle. No epochs, checkpoint
exports, validation, or test evaluation. Updated weights live only in the worker.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/osnet_training_probe"
MEMORY_LIMIT_MIB = 1024
WALL_LIMIT_SECONDS = 30


def peak_memory_mib():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024**2 if sys.platform == "darwin" else 1024)


def save_report(report):
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n")


def worker():
    # Start before importing the ML libraries. The parent enforces wall time
    # independently, including imports. This guard observes this worker only.
    stop = threading.Event()
    def watch_memory():
        while not stop.wait(0.05):
            peak = peak_memory_mib()
            if peak > MEMORY_LIMIT_MIB:
                save_report({"status": "stopped_memory_limit", "process_peak_memory_mib": round(peak, 1),
                             "memory_limit_mib": MEMORY_LIMIT_MIB, "checkpoint_saved": False})
                os._exit(124)
    threading.Thread(target=watch_memory, daemon=True).start()

    import numpy as np
    import pandas as pd
    from PIL import Image
    import torch
    from torch import nn
    from torch.nn import functional as F

    from src.reid.osnet import OSNet
    from src.reid.smoke_osnet import CHECKPOINT_SHA256, WEIGHTS

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    train = pd.read_csv(ROOT / "outputs/reid_split/gt/crops.csv")
    train = train[train.split == "train"].sort_values(["vehicle_id", "cam", "frame"])
    labels = {int(v): i for i, v in enumerate(sorted(train.vehicle_id.unique()))}
    multi = train.groupby("vehicle_id").cam.nunique()
    ids = sorted(multi[multi >= 2].index)[:2]
    if len(ids) != 2:
        raise ValueError("Two multi-camera training vehicles are required.")
    rows = []
    for identity in ids:
        part = train[train.vehicle_id == identity]
        for cam in sorted(part.cam.unique())[:2]:
            camera = part[part.cam == cam]
            rows.append(camera.iloc[len(camera) // 2])
    batch = pd.DataFrame(rows).reset_index(drop=True)
    if len(batch) != 4 or not batch.path.is_unique or not batch.split.eq("train").all():
        raise ValueError("Invalid training probe sample")
    batch.to_csv(OUT / "selected_images.csv", index=False)
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("Unexpected source checkpoint checksum")

    adapter = OSNet(WEIGHTS)
    net = adapter.net
    net.classifier = nn.Linear(512, len(labels))
    net.loss = "triplet"  # upstream OSNet returns (class logits, features)
    net.requires_grad_(True).train()
    images = []
    for path in batch.path:
        with Image.open(ROOT / path) as im:
            bgr = np.asarray(im.convert("RGB"))[:, :, ::-1].copy()
        images.append(adapter._prep(bgr))
    x = torch.from_numpy(np.stack(images))
    y = torch.tensor([labels[int(v)] for v in batch.vehicle_id], dtype=torch.long)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.001, momentum=0.9)
    before_backbone = net.conv1.conv.weight.detach().clone()
    before_classifier = net.classifier.weight.detach().clone()

    print("One step only | CPU | 2 threads | 4 images | 1 GiB memory guard | 30 s time limit", flush=True)
    start = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    logits, features = net(x)
    id_loss = F.cross_entropy(logits, y, label_smoothing=0.1)
    distances = torch.cdist(features, features)
    same = y[:, None].eq(y[None, :])
    positive = same & ~torch.eye(len(y), dtype=torch.bool)
    if not positive.any(dim=1).all() or not (~same).any(dim=1).all():
        raise ValueError("Every sample needs a positive and a negative in the batch")
    hard_positive = distances.masked_fill(~positive, -float("inf")).max(dim=1).values
    hard_negative = distances.masked_fill(same, float("inf")).min(dim=1).values
    triplet_loss = F.softplus(hard_positive - hard_negative).mean()
    loss = id_loss + triplet_loss
    if not torch.isfinite(loss):
        raise ValueError("Non-finite training loss")
    loss.backward()
    grad_norm = nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0, error_if_nonfinite=True)
    optimizer.step()  # exactly one update; there is no epoch/batch loop
    seconds = time.perf_counter() - start
    backbone_updated = not torch.equal(before_backbone, net.conv1.conv.weight.detach())
    classifier_updated = not torch.equal(before_classifier, net.classifier.weight.detach())
    if not backbone_updated or not classifier_updated:
        raise ValueError("Expected both backbone and classifier to update")
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("Source checkpoint unexpectedly changed")
    peak = peak_memory_mib()
    if peak > MEMORY_LIMIT_MIB:
        raise MemoryError("Memory limit exceeded")
    report = {
        "status": "completed", "model": "osnet_x0_25", "device": "cpu", "cpu_threads": 2,
        "steps": 1, "images": 4, "vehicle_ids": [int(v) for v in ids], "training_classes": len(labels),
        "split": "train", "input_width": 256, "input_height": 128,
        "id_loss": round(float(id_loss.detach()), 5), "triplet_loss": round(float(triplet_loss.detach()), 5),
        "total_loss": round(float(loss.detach()), 5), "gradient_norm_before_clipping": round(float(grad_norm), 5),
        "backbone_updated_in_memory": backbone_updated, "classifier_updated_in_memory": classifier_updated,
        "step_seconds": round(seconds, 3), "process_peak_memory_mib": round(peak, 1),
        "memory_limit_mib": MEMORY_LIMIT_MIB, "memory_poll_seconds": 0.05,
        "wall_limit_seconds": WALL_LIMIT_SECONDS, "checkpoint_saved": False,
        "source_checkpoint_unchanged": True, "quality_metrics": None,
        "note": "Resource/gradient check only. Updated model is discarded when the worker exits."
    }
    save_report(report)
    stop.set()
    print(json.dumps(report, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.worker:
        worker()
        return
    save_report({"status": "starting", "checkpoint_saved": False})
    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", VECLIB_MAXIMUM_THREADS="2")
    try:
        result = subprocess.run([sys.executable, "-u", "-m", "src.reid.probe_osnet_training", "--worker"],
                                cwd=ROOT, env=env, timeout=WALL_LIMIT_SECONDS)
    except subprocess.TimeoutExpired:
        # subprocess.run kills and waits for the worker before raising.
        save_report({"status": "stopped_time_limit", "wall_limit_seconds": WALL_LIMIT_SECONDS,
                     "checkpoint_saved": False})
        raise SystemExit("Training probe stopped at its 30-second limit.")
    if result.returncode:
        report = json.loads((OUT / "report.json").read_text())
        if report["status"] == "starting":
            save_report({"status": "failed", "exit_code": result.returncode, "checkpoint_saved": False})
        raise SystemExit(f"Worker stopped with exit code {result.returncode}; see {OUT / 'report.json'}")
    print("Worker exited. No trained weights were saved.", flush=True)


if __name__ == "__main__":
    main()
