"""Checks evaluate.py with fake fingerprints whose score we know:
perfect -> 1.0, random -> near 0, cheater -> as low as random (it only knows the same car on the same camera,
and those photos are left out)."""
import numpy as np
import pandas as pd
from evaluate import evaluate, load_photos

rng = np.random.default_rng(0)
photos = load_photos("val")


def fake(groups):
    """One random fingerprint per group; every photo gets its group's fingerprint."""
    group, names = pd.factorize(groups)
    return rng.normal(size=(len(names), 64))[group]


checks = {"perfect: each car its own": photos.vehicle_id,
          "random: each photo its own": photos.index,
          "cheater: each car and camera its own": photos.vehicle_id.astype(str) + photos.cam}
for name, groups in checks.items():
    print(f"{name:40} {evaluate(fake(groups), photos)}")
