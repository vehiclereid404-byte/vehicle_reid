"""Train OSNet x0.25, or check the complete training path with two tiny batches.

No action is implicit: choose --smoke or --train. Smoke mode has a 60-second
worker timeout and a sampled 1 GiB worker-memory guard. It never uses test images.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import re
import resource
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]


def triplet_loss(features, labels):
    import torch
    distances = torch.cdist(features, features)
    same = labels[:, None].eq(labels[None, :])
    positive = same & ~torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    if not positive.any(dim=1).all() or not (~same).any(dim=1).all():
        raise ValueError("Every sample needs another same-ID sample and a different-ID sample.")
    hard_positive = distances.masked_fill(~positive, -float("inf")).max(dim=1).values
    hard_negative = distances.masked_fill(same, float("inf")).min(dim=1).values
    return torch.nn.functional.softplus(hard_positive - hard_negative).mean()


def validate_splits(df):
    required = {"path", "vehicle_id", "group", "split", "role", "cam"}
    if not required.issubset(df.columns) or df[list(required)].isna().any().any():
        raise ValueError("Use the corrected shared crops.csv with complete labels.")
    if not df.split.isin(["train", "val", "test", "excluded"]).all():
        raise ValueError("Unknown split label")
    kept = df[df.split != "excluded"]
    for key in ["vehicle_id", "group"]:
        if (kept.groupby(key).split.nunique() > 1).any():
            raise ValueError(f"Split leakage in {key}")
    train, val = df[df.split == "train"], df[df.split == "val"]
    if train.empty or val.empty or not train.role.eq("train").all():
        raise ValueError("Non-empty train and validation splits are required.")
    if not val.role.isin(["query", "gallery"]).all():
        raise ValueError("Validation requires query/gallery roles.")
    return train.reset_index(drop=True), val.reset_index(drop=True)


def small_validation(val):
    """Two queries, two cross-camera positives, two distractors; smoke use only."""
    import pandas as pd
    queries, positives = [], []
    for _, part in val.sort_values(["vehicle_id", "cam", "frame"]).groupby("vehicle_id"):
        q = part[part.role == "query"].iloc[0]
        matches = part[(part.role == "gallery") & (part.cam != q.cam)]
        if not matches.empty:
            queries.append(q)
            positives.append(matches.iloc[0])
        if len(queries) == 2:
            break
    if len(queries) != 2:
        raise ValueError("Need two eligible validation identities for the code check.")
    used = [q.vehicle_id for q in queries]
    distractors = val[(val.role == "gallery") & ~val.vehicle_id.isin(used)]
    distractors = distractors.sort_values(["vehicle_id", "cam", "frame"]).groupby("vehicle_id").head(1).head(2)
    return pd.concat([pd.DataFrame(queries + positives), distractors], ignore_index=True)


def run(args):
    stop = threading.Event()
    def peak_mib():
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)
    def guard():
        while not stop.wait(0.05):
            if peak_mib() > 1024:
                print("Smoke worker stopped: memory exceeded 1 GiB.", file=sys.stderr, flush=True)
                os._exit(124)
    if args.smoke:
        threading.Thread(target=guard, daemon=True).start()

    import numpy as np
    import pandas as pd
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    # Explicitly opt into lightweight local file tracking (MLflow 3.x).
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    import mlflow
    from src.common.config import load_params
    from src.reid.osnet import OSNet
    from src.reid.osnet_eval import evaluate, read_bgr
    from src.reid.osnet_training_data import TrainingCrops, PKBatchSampler
    from src.reid.smoke_osnet import CHECKPOINT_SHA256

    start = time.perf_counter()
    params = load_params()
    settings = dict(params["reid"]["training"])
    settings["max_steps"] = args.max_steps
    for arg, key in [("epochs", "epochs"), ("identities", "identities_per_batch"), ("crops", "crops_per_identity")]:
        if getattr(args, arg) is not None:
            settings[key] = getattr(args, arg)
    if args.smoke:
        settings.update(epochs=1, identities_per_batch=2, crops_per_identity=2, eval_batch=2, cpu_threads=2)
        if args.device != "cpu":
            raise ValueError("The bounded smoke check is CPU-only.")
    if settings["epochs"] < 1:
        raise ValueError("epochs must be positive")
    seed = int(params["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(settings["cpu_threads"])
    torch.set_num_interop_threads(1)
    purpose = "smoke" if args.smoke else "training"
    out = ROOT / ("outputs/osnet_training_check" if args.smoke else "models/reid/osnet") / args.run
    if out.exists():
        raise ValueError(f"Run directory already exists; choose a new run name: {out}")
    if hashlib.sha256(args.weights.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("Training starts from the verified official ImageNet x0.25 checkpoint.")
    train, val = validate_splits(pd.read_csv(args.csv))
    class_ids = [int(v) for v in sorted(train.vehicle_id.unique())]
    if args.smoke:
        val = small_validation(val)
    model = OSNet(args.weights, batch=settings["eval_batch"], device=args.device)
    model.net.classifier = nn.Linear(512, len(class_ids)).to(args.device)
    model.net.loss = "triplet"
    model.net.requires_grad_(True)
    dataset = TrainingCrops(train, class_ids, args.data_root)
    sampler = PKBatchSampler(dataset.labels, settings["identities_per_batch"], settings["crops_per_identity"], seed)
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=0)
    optimizer = torch.optim.Adam(model.net.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=settings["epochs"])
    split_hash = hashlib.sha256(args.csv.read_bytes()).hexdigest()
    metadata = {"model_name": "osnet_x0_25", "purpose": purpose, "input_wh": [256, 128],
                "class_ids": class_ids, "split_sha256": split_hash, "seed": seed, "settings": settings,
                "source_checkpoint_sha256": CHECKPOINT_SHA256, "device": args.device,
                "torch_version": str(torch.__version__), "numpy_version": np.__version__}
    out.mkdir(parents=True)
    (out / "settings.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if args.smoke:
        val.to_csv(out / "smoke_validation_rows.csv", index=False)
    # Force local storage even if the shell has a remote tracking URI configured.
    mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
    mlflow.set_experiment(f"osnet_{purpose}")
    history, best, total_steps = [], -float("inf"), 0
    with mlflow.start_run(run_name=args.run):
        mlflow.log_params({**settings, "purpose": purpose, "seed": seed, "device": args.device,
                           "split_sha256": split_hash, "model": "osnet_x0_25"})
        for epoch in range(settings["epochs"]):
            sampler.set_epoch(epoch)
            model.net.train()
            epoch_loss, steps = 0.0, 0
            lr = optimizer.param_groups[0]["lr"]
            print(f"Epoch {epoch + 1}/{settings['epochs']} | device={args.device} | purpose={purpose}", flush=True)
            for step, (images, labels) in enumerate(loader):
                images, labels = images.to(args.device), labels.to(args.device)
                optimizer.zero_grad(set_to_none=True)
                logits, features = model.net(images)
                loss = nn.functional.cross_entropy(logits, labels, label_smoothing=settings["label_smoothing"])
                loss = loss + settings["triplet_weight"] * triplet_loss(features, labels)
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite loss; stopping training")
                loss.backward()
                nn.utils.clip_grad_norm_(model.net.parameters(), 5.0, error_if_nonfinite=True)
                optimizer.step()
                epoch_loss += float(loss.detach())
                steps += 1
                total_steps += 1
                if args.smoke and steps == 2:
                    break
                if steps % (10 if args.max_steps else 100) == 0:
                    print(f"  batches {steps}/{len(sampler)}, mean loss {epoch_loss / steps:.4f}", flush=True)
                if args.max_steps and total_steps >= args.max_steps:
                    break
            metrics = evaluate(model, val, args.data_root)
            row = {"epoch": epoch + 1, "steps": steps, "epoch_complete": steps == len(sampler),
                   "loss": epoch_loss / steps, "learning_rate": lr, **metrics}
            history.append(row)
            with (out / "history.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
                writer.writerows(history)
            prefix = "smoke_" if args.smoke else "val_"
            mlflow.log_metrics({"train_loss": row["loss"], **{prefix + k: v for k, v in metrics.items()}}, step=epoch + 1)
            if metrics["mAP"] > best:
                best = metrics["mAP"]
                checkpoint = {**metadata, "epoch": epoch + 1, "epoch_complete": row["epoch_complete"],
                              "total_steps": total_steps, "validation_metrics": metrics,
                              "model_state": {k: v.detach().cpu().clone() for k, v in model.net.state_dict().items()}}
                torch.save(checkpoint, out / "best.pt")
                (out / "best_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
            scheduler.step()
            print(json.dumps(row), flush=True)
            if args.max_steps and total_steps >= args.max_steps:
                break
        mlflow.log_artifact(str(out / "history.csv"))
        mlflow.log_artifact(str(out / "settings.json"))
    reload_verified = None
    if args.smoke:
        probe_crops = [read_bgr(args.data_root / p) for p in val.path.iloc[:2]]
        expected = model.embed(probe_crops)
        loaded = OSNet(out / "best.pt", batch=2, allow_smoke=True)
        np.testing.assert_allclose(loaded.embed(probe_crops), expected, atol=1e-6, rtol=1e-5)
        reload_verified = True
    if hashlib.sha256(args.weights.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("Source checkpoint unexpectedly changed")
    report = {"status": "completed", "purpose": purpose, "steps": total_steps,
              "full_epochs_completed": sum(int(r["epoch_complete"]) for r in history),
              "step_limit": args.max_steps,
              "validation_images": len(val), "checkpoint_reload_verified": reload_verified,
              "source_checkpoint_unchanged": True, "test_images_used": 0,
              "elapsed_seconds_excluding_imports": round(time.perf_counter() - start, 3),
              "process_peak_memory_mib": round(peak_mib(), 1), "checkpoint": str(out / "best.pt")}
    if args.smoke and (total_steps != 2 or peak_mib() > 1024):
        raise ValueError("Smoke check exceeded its step or memory limit")
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    stop.set()
    print(json.dumps(report, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--train", action="store_true")
    ap.add_argument("--run", required=True)
    ap.add_argument("--csv", type=Path, default=ROOT / "outputs/reid_split/gt/crops.csv")
    ap.add_argument("--data-root", type=Path, default=ROOT)
    ap.add_argument("--weights", type=Path, default=ROOT / "models/reid/osnet_smoke/osnet_x0_25_imagenet.pth")
    ap.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--identities", type=int)
    ap.add_argument("--crops", type=int)
    ap.add_argument("--max-steps", type=int, help="Stop after this many total updates, then validate; records partial epochs.")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.max_steps is not None and (args.max_steps < 1 or args.smoke):
        ap.error("--max-steps must be positive and is only supported with --train.")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run):
        ap.error("Run name must contain only letters, numbers, underscores and hyphens.")
    if args.smoke and not args.worker:
        env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", VECLIB_MAXIMUM_THREADS="2")
        try:
            result = subprocess.run([sys.executable, "-u", "-m", "src.reid.osnet_train", *sys.argv[1:], "--worker"],
                                    cwd=ROOT, env=env, timeout=60)
        except subprocess.TimeoutExpired:
            raise SystemExit("Smoke worker killed at the 60-second limit.")
        raise SystemExit(result.returncode)
    run(args)


if __name__ == "__main__":
    main()
