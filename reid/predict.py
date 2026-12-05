"""Fingerprints of the query and gallery photos of a split, for example
    python reid/predict.py val
-> runs/<run>/fingerprints/<split>.npy, one row per photo, in the order of load_photos(split)."""
import importlib
import sys

import numpy as np
import torch
import truststore
from PIL import Image
from evaluate import load_photos
from settings import MODEL, REID, RUN

BATCH = 32

truststore.inject_into_ssl()                       # the university proxy re-signs web traffic (weights download)
torch.manual_seed(0)                               # parts that start random (the camera table) start the same each time
model_file = importlib.import_module(f"models.{MODEL}")
model = model_file.load(RUN)

for split in sys.argv[1:] or ["val"]:
    photos = load_photos(split)
    cams = photos.cam.str[3:].astype(int) - 1      # cam01 -> 0
    rows = []
    for start in range(0, len(photos), BATCH):
        images = [Image.open(REID / f).convert("RGB") for f in photos.file[start:start + BATCH]]
        rows.append(model_file.fingerprints(model, images, cams[start:start + BATCH].tolist()))
        if start % (BATCH * 10) == 0:
            print(f"{split}: {start + len(images)} of {len(photos)} photos", flush=True)
    (RUN / "fingerprints").mkdir(parents=True, exist_ok=True)
    np.save(RUN / "fingerprints" / f"{split}.npy", np.concatenate(rows))
    print(f"{split} done: {len(photos)} fingerprints of {rows[0].shape[1]} numbers")
