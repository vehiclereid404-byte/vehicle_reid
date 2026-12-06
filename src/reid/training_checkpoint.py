"""Atomic CPU training snapshots with optimizer, scheduler and random state."""
import os
import random
from pathlib import Path

import numpy as np
import torch


def atomic_save(value, destination):
    destination = Path(destination)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    try:
        with temporary.open("wb") as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def snapshot(net, optimizer, scheduler, metadata, progress):
    numpy_state = np.random.get_state()
    return {**metadata, "resume_version": 1, "progress": dict(progress),
            "model_state": net.state_dict(), "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
            "numpy_rng": [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]]}


def restore(checkpoint, net, optimizer, scheduler, metadata):
    if checkpoint.get("resume_version") != 1:
        raise ValueError("An inference-only checkpoint cannot resume training.")
    for key, value in metadata.items():
        if checkpoint.get(key) != value:
            raise ValueError(f"Resume configuration mismatch: {key}")
    net.load_state_dict(checkpoint["model_state"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    scheduler.load_state_dict(checkpoint["scheduler_state"])
    random.setstate(checkpoint["python_rng"])
    torch.set_rng_state(checkpoint["torch_rng"])
    rng = checkpoint["numpy_rng"]
    np.random.set_state((rng[0], np.asarray(rng[1], dtype=np.uint32), *rng[2:]))
    return dict(checkpoint["progress"])
