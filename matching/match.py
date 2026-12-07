"""Matches the tracks of all cameras into vehicles, with the matcher in settings.py, for example
    python matching/match.py val test
Needs the tracks' fingerprints from reid/fingerprint_tracks.py. -> runs/<run>/<split>.csv: cam, track_id, vehicle."""
import importlib
import sys

import numpy as np
from evaluate import load_tracks
from settings import MATCHER, REID, RUN, TRACKS


def load_inputs(split):
    """One row per track (cam, track_id, first, last) and, in the same order, its fingerprint."""
    saved = np.load(REID / "tracks" / TRACKS / f"{split}.npz")         # cam, track_id, fingerprint
    spans = load_tracks(split).groupby(["cam", "track_id"]).frame.agg(first="min", last="max").reset_index()
    tracks = spans.set_index(["cam", "track_id"]).loc[list(zip(saved["cam"], saved["track_id"]))].reset_index()
    return tracks, saved["fingerprint"]


def main():
    matcher = importlib.import_module(f"matchers.{MATCHER}")
    RUN.mkdir(parents=True, exist_ok=True)
    for split in sys.argv[1:] or ["val"]:
        tracks, fingerprints = load_inputs(split)
        tracks["vehicle"] = matcher.match(tracks, fingerprints)
        tracks[["cam", "track_id", "vehicle"]].to_csv(RUN / f"{split}.csv", index=False)
        print(f"{split}: {len(tracks)} tracks -> {tracks.vehicle.nunique()} vehicles")


if __name__ == "__main__":
    main()
