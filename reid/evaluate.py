"""Grades ReID fingerprints: for each query photo, sort the gallery from most to least similar, and see where
the same car from another camera lands. mAP: are all the right photos near the top. Rank-k: is a right one among
the first k. mINP: how far down the last (hardest) right photo is."""
import sys

import numpy as np
import pandas as pd
from settings import REID, RUN


def load_photos(split):
    """The query and gallery photos of a split (val or test): file, role, vehicle_id, cam, ..."""
    photos = pd.read_csv(REID / "crops.csv")
    return photos[photos.split == split].reset_index(drop=True)


def evaluate(fingerprints, photos):
    """mAP, Rank-1, Rank-5, Rank-10 and mINP. fingerprints: one row per photo, in the same order as photos."""
    f = fingerprints / np.linalg.norm(fingerprints, axis=1, keepdims=True)  # length 1: a dot product is the cosine similarity
    is_query = (photos.role == "query").to_numpy()
    similarity = f[is_query] @ f[~is_query].T                              # one row per query, one column per gallery photo
    car, cam = photos.vehicle_id[~is_query].to_numpy(), photos.cam[~is_query].to_numpy()

    aps, inps, first = [], [], []
    for i, q in enumerate(photos[is_query].itertuples()):
        keep = ~((car == q.vehicle_id) & (cam == q.cam))                  # leave out the same car on the same camera
        order = np.argsort(-similarity[i, keep])                           # most similar first
        right = car[keep][order] == q.vehicle_id                           # True where the sorted photo is the same car
        position = np.flatnonzero(right) + 1                               # where the right photos land (1 = top)
        aps.append(np.mean(np.arange(1, len(position) + 1) / position))   # right so far / position, averaged
        inps.append(len(position) / position[-1])                          # all right ones / position of the last one
        first.append(position[0])                                          # where the first right photo lands
    first = np.array(first)
    rank = {f"Rank-{k}": round(float(np.mean(first <= k)), 4) for k in (1, 5, 10)}   # a right one among the first k
    return {"mAP": round(float(np.mean(aps)), 4), **rank, "mINP": round(float(np.mean(inps)), 4)}


def main():
    print("run:", RUN.name)
    for split in sys.argv[1:] or ["val"]:
        print(split, evaluate(np.load(RUN / "fingerprints" / f"{split}.npy"), load_photos(split)))


if __name__ == "__main__":
    main()