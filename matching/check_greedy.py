"""Checks matchers/greedy.py on small made-up cases whose right answer is known. For example
    python matching/check_greedy.py
Each case prints the vehicle numbers and stops with an error if they are wrong.

The tracks: a car seen on cam01, cam02 and cam03 (15 frames = 1 s). It leaves cam01 and appears on cam02 30 s later,
stays 30 s, and appears on cam03 48 s after leaving cam02 (typical times: matching/travel_times_train.json).
So cam01 -> cam02 30 s, cam02 -> cam03 48 s, cam01 -> cam03 108 s: every gap fits the fixed and the learned windows."""
import itertools

import numpy as np
import pandas as pd
from matchers import greedy

FPS = 15
TRACKS = pd.DataFrame({"cam": ["cam01", "cam02", "cam03"], "track_id": [1, 2, 3],
                       "first": [0, 10 * FPS + 30 * FPS, 0], "last": [10 * FPS, 0, 0]})
TRACKS.loc[1, "last"] = TRACKS.loc[1, "first"] + 30 * FPS               # 30 s on cam02
TRACKS.loc[2, "first"] = TRACKS.loc[1, "last"] + 48 * FPS               # 48 s later on cam03
TRACKS.loc[2, "last"] = TRACKS.loc[2, "first"] + 10 * FPS


def fingerprints(sim_ab, sim_bc, sim_ac):
    """Three fingerprints A, B, C with exactly these similarities (from their Gram matrix)."""
    gram = np.array([[1, sim_ab, sim_ac], [sim_ab, 1, sim_bc], [sim_ac, sim_bc, 1]])
    values, vectors = np.linalg.eigh(gram)
    return vectors * np.sqrt(np.clip(values, 0, None))


def check(name, f, one_vehicle):
    for pairs, windows, chains in itertools.product(["neighbours", "all"], ["fixed", "learned"], [True, False]):
        if pairs == "all" and windows == "fixed":
            continue                                                    # not a variant we use
        greedy.PAIRS, greedy.WINDOWS, greedy.CHAINS, greedy.THRESHOLD = pairs, windows, chains, 0.7
        vehicle = greedy.match(TRACKS, f)
        expected = one_vehicle(chains)
        print(f"{name:42} {pairs:10} {windows:7} chains={chains!s:5} vehicles {vehicle.tolist()}  "
              f"{'one vehicle' if expected else 'not one vehicle'} expected")
        assert (len(set(vehicle)) == 1) == expected, "wrong answer"


# 1. All three look alike: always one vehicle (with chains or without). This is the case that failed before the fix
#    with neighbours + no chains: cam01 and cam03 are not neighbours, so their time was never "allowed".
check("all alike (0.9 / 0.9 / 0.9)", fingerprints(0.9, 0.9, 0.9), lambda chains: True)

# 2. A~B and B~C, but A and C look different (0.4): with chains one vehicle; without chains not.
check("A~B, B~C, A not~C (0.84 / 0.84 / 0.4)", fingerprints(0.84, 0.84, 0.4), lambda chains: chains)
print("all checks passed")
