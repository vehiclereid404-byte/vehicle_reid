"""The baseline matcher. Two tracks can be the same vehicle if they are on neighbouring cameras and the second starts
MIN_GAP to MAX_GAP seconds after the first ends. Such pairs are joined, most similar first, while their similarity is
at least THRESHOLD and no vehicle gets two tracks on one camera."""
import numpy as np

FPS = 15
MIN_GAP, MAX_GAP = 20, 65          # seconds between two cameras (analysis/matching/look_at_data.py: 95% of moves)
THRESHOLD = 0.7                    # chosen on val with analysis/matching/choose_threshold.py


def match(tracks, fingerprints):
    f = fingerprints / np.linalg.norm(fingerprints, axis=1, keepdims=True)
    similarity = f @ f.T                                                # every track with every track, 1 = identical
    cam = tracks.cam.str[3:].astype(int).to_numpy()                     # cam01 -> 1
    gap = (tracks["first"].to_numpy()[None, :] - tracks["last"].to_numpy()[:, None]) / FPS   # end of i -> start of j
    allowed = (np.abs(cam[:, None] - cam[None, :]) == 1) & (gap >= MIN_GAP) & (gap <= MAX_GAP)
    pairs = sorted(zip(*np.nonzero(allowed & (similarity >= THRESHOLD))), key=lambda p: -similarity[p])

    vehicle = np.arange(len(tracks))                                    # every track starts as its own vehicle
    for i, j in pairs:
        a, b = vehicle[i], vehicle[j]
        if a != b and not set(cam[vehicle == a]) & set(cam[vehicle == b]):    # never two tracks on one camera
            vehicle[vehicle == b] = a
    return vehicle
