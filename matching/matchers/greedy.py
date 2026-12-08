"""The greedy matcher. Two tracks on different cameras can be the same vehicle if their time gap fits (the second
starts a plausible number of seconds after the first ends) and their fingerprints are similar enough. Such pairs are
joined, most similar first, and no vehicle gets two tracks on one camera.

Three switches (set in matching/settings.py; a sweep can also change them here, e.g. greedy.CHAINS = False):
- PAIRS     "neighbours": only neighbouring cameras (cam01-cam02, cam02-cam03, cam03-cam04); "all": any two cameras
- WINDOWS   "fixed": MIN_GAP to MAX_GAP seconds for every pair; "learned": the range of that ordered camera pair,
            measured on train (matching/travel_times.py), e.g. cam01->cam02 20-53 s, cam02->cam03 36-72 s
- CHAINS    True: joining A~B and then B~C makes A, B, C one vehicle, even if A and C are not similar;
            False: two groups join only if EVERY pair of tracks across them passes the threshold and the time check
The defaults (neighbours, fixed, chains) are Udhay's original matcher, with the same results.
The second idea (learned windows, all pairs, no chains) comes from Mila's AppearanceTimeMatcher
(src/matching/appearance_time.py, branch reid/osnet-cross-camera)."""
import json

import numpy as np
from settings import PAIRS, REID, THRESHOLDS, TRAVEL_TIMES, WINDOWS, CHAINS

FPS = 15
MIN_GAP, MAX_GAP = 20, 65          # seconds between two cameras (analysis/matching/look_at_data.py: 95% of moves)
THRESHOLD = THRESHOLDS[REID.name]  # chosen on val with analysis/matching/choose_threshold.py


def learned_windows():
    """The allowed gap of every ordered camera pair, in frames: lo[a, b], hi[a, b] for a car leaving camera a and
    appearing on camera b (cameras numbered 1-4; index 0 unused). A pair never seen in train allows nothing."""
    pairs = json.loads(TRAVEL_TIMES.read_text())["pairs"]
    lo, hi = np.full((5, 5), np.inf), np.full((5, 5), -np.inf)
    for name, w in pairs.items():                                       # "cam01->cam02": {"lo": ..., "hi": ...}
        a, b = (int(c[3:]) for c in name.split("->"))
        lo[a, b], hi[a, b] = w["lo"], w["hi"]
    return lo, hi


def match(tracks, fingerprints):
    """tracks: cam, track_id, first, last (one row per track); fingerprints: one row per track, same order.
    Returns one vehicle number per track."""
    f = fingerprints / np.linalg.norm(fingerprints, axis=1, keepdims=True)
    similarity = f @ f.T                                                # every track with every track, 1 = identical
    cam = tracks.cam.str[3:].astype(int).to_numpy()                     # cam01 -> 1
    gap = tracks["first"].to_numpy()[None, :] - tracks["last"].to_numpy()[:, None]   # frames from end of i to start of j

    # 1. Which pairs (i before j) may be the same vehicle at all: the right cameras and a plausible gap.
    if PAIRS == "neighbours":
        cameras_ok = np.abs(cam[:, None] - cam[None, :]) == 1
    else:
        cameras_ok = cam[:, None] != cam[None, :]
    if WINDOWS == "fixed":
        time_ok = (gap / FPS >= MIN_GAP) & (gap / FPS <= MAX_GAP)
    else:
        lo, hi = learned_windows()
        time_ok = (gap >= lo[cam[:, None], cam[None, :]]) & (gap <= hi[cam[:, None], cam[None, :]])
    allowed = cameras_ok & time_ok             # allowed[i, j]: j starts after i ends (gaps are never negative here)

    # 2. The candidate pairs, most similar first.
    pairs = sorted(zip(*np.nonzero(allowed & (similarity >= THRESHOLD))), key=lambda p: -similarity[p])

    # 3. Join them one by one. For the no-chains check, two tracks of the merged vehicle "fit" if
    #    - they are similar enough (every pair, whatever the cameras), and
    #    - their time gap is plausible, IF the matcher compares that camera pair at all (cameras_ok). With PAIRS =
    #      "neighbours", cam01 and cam03 are never compared directly: a car going cam01 -> cam02 -> cam03 has its time
    #      checked on cam01 -> cam02 and cam02 -> cam03, and cam01 -> cam03 follows from those two. (Fixed 2026-12-08:
    #      the time check used to apply to cam01-cam03 as well, which no pair can pass with "neighbours", so no vehicle
    #      seen by 3 or 4 cameras could ever form. Val has no such vehicle, test has 12; matching/check_greedy.py.)
    compared = cameras_ok | cameras_ok.T
    fit = (similarity >= THRESHOLD) & ((allowed | allowed.T) | ~compared)
    vehicle = np.arange(len(tracks))                                    # every track starts as its own vehicle
    for i, j in pairs:
        a, b = vehicle[i], vehicle[j]
        if a == b or set(cam[vehicle == a]) & set(cam[vehicle == b]):  # same vehicle already, or two tracks on one camera
            continue
        if not CHAINS and not fit[np.ix_(vehicle == a, vehicle == b)].all():   # some pair across the groups doesn't fit
            continue
        vehicle[vehicle == b] = a
    return vehicle
