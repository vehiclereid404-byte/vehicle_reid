"""Resumable CPU-only OSNet training, invoked by local_guarded_train --chunk.

Snapshots include the next batch cursor and all random/optimizer/scheduler state.
Validation and scheduler advancement occur only after a full training epoch.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seconds", type=float, default=90)
    parser.add_argument("--steps", type=int, default=None, help="Optional per-segment test limit")
    args = parser.parse_args()
    import re
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run):
        parser.error("Invalid run name")
    if not 0 < args.seconds <= 90 or (args.steps is not None and args.steps < 1):
        parser.error("Use 0 < seconds <= 90 and a positive optional step limit")
    started = time.monotonic()
    import numpy as np
    import pandas as pd
    import torch
    from torch import nn
    from src.common.config import load_params
    from src.reid.osnet import OSNet
    from src.reid.osnet_eval import evaluate
    from src.reid.osnet_train import triplet_loss, validate_splits
    from src.reid.osnet_training_data import TrainingCrops, PKBatchSampler
    from src.reid.smoke_osnet import CHECKPOINT_SHA256, WEIGHTS
    from src.reid.training_checkpoint import atomic_save, snapshot, restore

    out = ROOT / "models/reid/osnet" / args.run
    last = out / "last.pt"
    if args.resume and not last.is_file():
        raise ValueError("No resumable last.pt for this run")
    if not args.resume and out.exists():
        raise ValueError("Run exists; use --resume or a new name")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    params = load_params()
    settings = dict(params["reid"]["training"])
    settings.update(epochs=1, identities_per_batch=2, crops_per_identity=2, cpu_threads=2)
    seed = int(params["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    csv_path = ROOT / "outputs/reid_split/gt/crops.csv"
    train, val = validate_splits(pd.read_csv(csv_path))
    class_ids = [int(v) for v in sorted(train.vehicle_id.unique())]
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("Unexpected source weights")
    adapter = OSNet(WEIGHTS, batch=settings["eval_batch"], device="cpu")
    net = adapter.net
    net.classifier = nn.Linear(512, len(class_ids))
    net.loss = "triplet"
    net.requires_grad_(True)
    optimizer = torch.optim.Adam(net.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=settings["epochs"])
    dataset = TrainingCrops(train, class_ids, ROOT)
    sampler = PKBatchSampler(dataset.labels, 2, 2, seed)
    # Refuse to silently change training semantics when continuing a saved run.
    source_files = ["osnet_train_chunk.py", "training_checkpoint.py", "osnet_training_data.py", "osnet.py", "osnet_train.py"]
    code_hash = hashlib.sha256(b"".join((ROOT / "src/reid" / p).read_bytes() for p in source_files)).hexdigest()
    metadata = {"model_name": "osnet_x0_25", "purpose": "training", "input_wh": [256, 128],
                "class_ids": class_ids, "split_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
                "source_checkpoint_sha256": CHECKPOINT_SHA256, "settings": settings, "seed": seed,
                "device": "cpu", "torch_version": str(torch.__version__), "code_sha256": code_hash}
    progress = {"epoch": 0, "next_batch": 0, "total_steps": 0, "epoch_loss_sum": 0.0,
                "history": [], "best_map": -1.0}
    if args.resume:
        state = torch.load(last, map_location="cpu", weights_only=True)
        progress = restore(state, net, optimizer, scheduler, metadata)
        del state
    else:
        out.mkdir(parents=True)
        (out / "settings.json").write_text(json.dumps(metadata, indent=2) + "\n")
    sampler.set_epoch(progress["epoch"])
    if not 0 <= progress["next_batch"] <= len(sampler):
        raise ValueError("Invalid checkpoint batch cursor")
    initial_steps = progress["total_steps"]
    def save():
        atomic_save(snapshot(net, optimizer, scheduler, metadata, progress), last)
    save()
    print(f"Starting at step {initial_steps}; epoch {progress['epoch'] + 1}; next batch {progress['next_batch']}/{len(sampler)}", flush=True)
    net.train()
    while progress["epoch"] < settings["epochs"]:
        elapsed = time.monotonic() - started
        if progress["next_batch"] == len(sampler):
            # Keep enough headroom before the independent 120-second watchdog.
            # A pending validation is resumed before any further gradient update.
            if elapsed > 40:
                print("Epoch updates complete; validation deferred to the next segment.", flush=True)
                break
            print("Validating the completed epoch...", flush=True)
            metrics = evaluate(adapter, val, ROOT)
            row = {"epoch": progress["epoch"] + 1, "steps": len(sampler), "epoch_complete": True,
                   "loss": progress["epoch_loss_sum"] / len(sampler), **metrics}
            progress["history"].append(row)
            if metrics["mAP"] > progress["best_map"]:
                atomic_save({**metadata, "model_state": net.state_dict(), "epoch": progress["epoch"] + 1,
                             "epoch_complete": True, "total_steps": progress["total_steps"],
                             "validation_metrics": metrics}, out / "best.pt")
                progress["best_map"] = metrics["mAP"]
            scheduler.step()
            progress.update(epoch=progress["epoch"] + 1, next_batch=0, epoch_loss_sum=0.0)
            save()
            print(json.dumps(row), flush=True)
            break  # This command targets one full epoch only.
        if elapsed >= args.seconds or (args.steps and progress["total_steps"] - initial_steps >= args.steps):
            break
        indices = sampler.batches[progress["next_batch"]]
        samples = [dataset[i] for i in indices]
        images = torch.stack([x for x, _ in samples])
        labels = torch.tensor([label for _, label in samples], dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        logits, features = net(images)
        loss = nn.functional.cross_entropy(logits, labels, label_smoothing=settings["label_smoothing"])
        loss = loss + settings["triplet_weight"] * triplet_loss(features, labels)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite training loss")
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        progress["next_batch"] += 1
        progress["total_steps"] += 1
        progress["epoch_loss_sum"] += float(loss.detach())
        if progress["total_steps"] % 10 == 0:
            save()
        if progress["total_steps"] % 50 == 0:
            print(f"Saved step {progress['total_steps']}; batch {progress['next_batch']}/{len(sampler)}; elapsed {time.monotonic() - started:.1f} s", flush=True)
    save()
    if progress["history"]:
        with (out / "history.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(progress["history"][0]))
            writer.writeheader()
            writer.writerows(progress["history"])
    report = {"status": "epoch_completed" if progress["epoch"] == settings["epochs"] else "paused",
              "resumed": args.resume, "initial_steps": initial_steps, "total_steps": progress["total_steps"],
              "segment_steps": progress["total_steps"] - initial_steps, "next_batch": progress["next_batch"],
              "batches_per_epoch": len(sampler), "full_epochs_completed": progress["epoch"],
              "elapsed_seconds": round(time.monotonic() - started, 2),
              "process_peak_memory_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024), 1),
              "checkpoint": str(last), "test_images_used": 0}
    (out / "segment_report.json").write_text(json.dumps(report, indent=2) + "\n")
    with (out / "segments.jsonl").open("a") as stream:
        stream.write(json.dumps(report) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
