"""Chooses ONE matcher variant for both ReID models, and each model's own similarity threshold, on val.
    python analysis/matching/choose_variant.py
-> work/matching_sweep_val.csv (every model x variant x threshold) and the choice, printed.

Why: to compare the two pipelines fairly, both must be matched by the same matcher. The matcher's switches
(matching/matchers/greedy.py: PAIRS, WINDOWS, CHAINS) are therefore chosen once, for both models together. Only the
threshold is chosen per model, because each model's similarities have their own scale (a TransReID 0.7 is not an
OSNet 0.7).

The rule, fixed before looking at the numbers:
1. For each model and variant: the threshold with the highest val IDF1 (0.30 to 0.95, steps of 0.05).
2. The variant with the highest AVERAGE of the two models' best IDF1 wins.
3. If another variant is within 0.005 of the winner, the simpler one wins (fewer changes from Udhay's original,
   neighbours-fixed-chains): differences that small are one or two links in val.
Everything uses the perfect tracks (labels), so only ReID and the matcher differ. Test is not touched.

Next to IDF1 (matching/evaluate.py), link precision and recall say WHY a variant is better:
- a link = two tracks on different cameras that are made the same vehicle;
- precision = joined pairs that are right / all joined pairs (low: look-alikes joined, "false merges");
- recall = true pairs that were joined / all true pairs (low: real pairs missed).
Rows marked "appearance only" have no time check at all; they show what the time window is worth and are not
candidates."""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]          # the project folder
sys.path.insert(0, str(ROOT / "matching"))          # to use the matching code
from evaluate import evaluate, load_tracks, load_truth   # noqa: E402
from matchers import greedy                              # noqa: E402
from settings import DATASET                             # noqa: E402

MODELS = ["transreid_256", "osnet_x025_e20"]       # ReID runs with fingerprints of the perfect tracks
THRESHOLDS = np.arange(0.30, 0.96, 0.05).round(2)
VARIANTS = [("neighbours", "fixed", True),         # Udhay's original: the simplest, listed first
            ("neighbours", "fixed", False),
            ("neighbours", "learned", True),
            ("neighbours", "learned", False),
            ("all", "learned", True),
            ("all", "learned", False)]             # Mila's AppearanceTimeMatcher idea
# ("all", "fixed", ...) is left out: one 20-65 s window also for cam01 -> cam03 or cam04 makes no sense.
TIE = 0.005
OUT = ROOT / "work" / "matching_sweep_val.csv"


def load_fingerprints(reid, tracks):
    """The model's fingerprint for every track in `tracks` (cam, track_id, first, last), in the same order.
    Like matching/match.py's load_inputs, but for any ReID run."""
    saved = np.load(ROOT / "runs" / reid / "tracks" / "labels" / "val.npz")
    row = {(c, int(t)): i for i, (c, t) in enumerate(zip(saved["cam"], saved["track_id"]))}
    return saved["fingerprint"][[row[(c, t)] for c, t in zip(tracks.cam, tracks.track_id)]]


def links(tracks, vehicle):
    """All pairs of tracks on different cameras that share a vehicle number: a set of ((cam, id), (cam, id))."""
    keys = list(zip(tracks.cam, tracks.track_id))
    out = set()
    for _, members in pd.Series(range(len(keys))).groupby(np.asarray(vehicle)):
        for i, j in itertools.combinations(sorted(members, key=lambda k: keys[k]), 2):
            if keys[i][0] != keys[j][0]:
                out.add((keys[i], keys[j]))
    return out


def main():
    truth, boxes = load_truth("val"), load_tracks("val")
    tracks = boxes.groupby(["cam", "track_id"]).frame.agg(first="min", last="max").reset_index()
    ids = pd.read_csv(DATASET / "cross_camera" / "global_ids.csv")
    true_links = links(tracks, tracks.merge(ids, on=["cam", "track_id"]).global_id)
    print(f"val: {len(tracks)} tracks, {truth.vehicle.nunique()} vehicles, {len(true_links)} true links")

    rows = []
    no_time = [(pairs, "none", chains) for pairs, chains in [("all", True), ("all", False)]]
    for reid in MODELS:
        fingerprints = load_fingerprints(reid, tracks)
        for (pairs, windows, chains), threshold in itertools.product(VARIANTS + no_time, THRESHOLDS):
            greedy.PAIRS, greedy.CHAINS, greedy.THRESHOLD = pairs, chains, threshold
            greedy.WINDOWS = "fixed" if windows == "none" else windows
            greedy.MIN_GAP, greedy.MAX_GAP = (-np.inf, np.inf) if windows == "none" else (20, 65)   # none = any gap
            vehicle = greedy.match(tracks, fingerprints)
            guess = boxes.merge(tracks[["cam", "track_id"]].assign(vehicle=vehicle), on=["cam", "track_id"])
            made = links(tracks, vehicle)
            right = len(made & true_links)
            rows.append({"model": reid, "variant": f"{pairs}-{windows}-{'chains' if chains else 'nochains'}",
                         "threshold": threshold, "IDF1": evaluate(truth, guess)["IDF1"],
                         "vehicles": len(set(vehicle)), "links": len(made), "right links": right,
                         "link precision": round(right / len(made), 3) if made else np.nan,
                         "link recall": round(right / len(true_links), 3)})
        print(f"{reid}: done")
    sweep = pd.DataFrame(rows)
    OUT.parent.mkdir(exist_ok=True)
    sweep.to_csv(OUT, index=False)

    # 1. each model's best threshold per variant (highest IDF1; on a tie the lower threshold, the first one found)
    best = sweep.loc[sweep.groupby(["variant", "model"], sort=False).IDF1.idxmax()]
    table = best.pivot(index="variant", columns="model", values=["IDF1", "threshold"])
    table[("IDF1", "average")] = table["IDF1"][MODELS].mean(axis=1)
    order = [f"{p}-{w}-{'chains' if c else 'nochains'}" for p, w, c in VARIANTS + no_time]
    print("\nbest threshold per model and variant (val, perfect tracks):")
    print(table.loc[order].round(4).to_string())

    # 2. + 3. the winner among the candidates: highest average, but a simpler variant within TIE wins
    candidates = table.loc[order[:len(VARIANTS)], ("IDF1", "average")]
    chosen = next(v for v in candidates.index if candidates[v] >= candidates.max() - TIE)   # VARIANTS: simplest first
    print(f"\nchosen variant: {chosen} (best average {candidates.max():.4f}, chosen {candidates[chosen]:.4f})")
    print(best[best.variant == chosen].to_string(index=False))
    print("saved:", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
