"""Small crop dataset and deterministic P identities x K images batch sampler."""
import random

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset, Sampler

from src.reid.osnet import preprocess_bgr


class TrainingCrops(Dataset):
    def __init__(self, rows, class_ids, root):
        if rows.empty or not rows.split.eq("train").all():
            raise ValueError("TrainingCrops accepts only non-empty train rows.")
        self.rows, self.root = rows.reset_index(drop=True), root
        label_of = {int(v): i for i, v in enumerate(class_ids)}
        self.labels = [label_of[int(v)] for v in self.rows.vehicle_id]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        with Image.open(self.root / self.rows.path.iloc[index]) as im:
            rgb = im.convert("RGB")
        if random.random() < 0.5:
            rgb = ImageOps.mirror(rgb)
        x = preprocess_bgr(np.asarray(rgb)[:, :, ::-1].copy())
        return torch.from_numpy(x), self.labels[index]


class PKBatchSampler(Sampler):
    def __init__(self, labels, identities=2, crops=2, seed=42):
        self.p, self.k, self.seed = identities, crops, seed
        self.by_id = {}
        for i, label in enumerate(labels):
            self.by_id.setdefault(int(label), []).append(i)
        if self.p < 2 or self.k < 2 or len(self.by_id) < self.p:
            raise ValueError("Need P >= 2 identities and K >= 2 crops, with at least P identities available.")
        self.set_epoch(0)

    def set_epoch(self, epoch):
        rng = np.random.default_rng(self.seed + epoch)
        groups = {}
        for label, indices in sorted(self.by_id.items()):
            shuffled = rng.permutation(indices).tolist()
            padding = (-len(shuffled)) % self.k
            if padding:
                shuffled.extend(rng.choice(indices, padding, replace=True).tolist())
            groups[label] = [shuffled[i:i + self.k] for i in range(0, len(shuffled), self.k)]
        self.batches = []
        while len(groups) >= self.p:
            chosen = rng.choice(list(groups), self.p, replace=False)
            batch = []
            for label in chosen:
                batch.extend(groups[label].pop())
                if not groups[label]:
                    del groups[label]
            self.batches.append(batch)

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)
