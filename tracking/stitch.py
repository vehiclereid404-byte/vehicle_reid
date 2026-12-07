"""Links track pieces that were split by a short occlusion (e.g. a car behind the monument).
    python tracking/stitch.py val
Reads runs/<run>/<split>/<cam>.csv, writes runs/<run>_stitched/<split>/<cam>.csv (same columns)."""
import sys

import numpy as np
import pandas as pd
from settings import CAMS, RUN

MAX_GAP = 30        # frames: B must start at most this many frames after A ends (2 s at 15 fps)
MAX_DIST_W = 4.0    # B must start within this many box widths of where A would be by then
VEL_ROWS = 5        # A's speed is measured over its last 5 rows


def track_ends(tracks):
    """One row per track: first frame + point, last frame + point, last box width, speed (vx, vy).
    Point = bottom-centre of the box, where the car touches the road."""
    t = tracks.sort_values(["track_id", "frame"]).copy()
    t["bx"] = (t.x1 + t.x2) / 2
    t["by"] = t.y2
    groups = t.groupby("track_id")
    first, last = groups.first(), groups.last()

    tail = groups.tail(VEL_ROWS).groupby("track_id")          # the last 5 rows of every track
    frames = (tail.frame.last() - tail.frame.first()).clip(lower=1)   # at least 1: no division by 0
    vx = (tail.bx.last() - tail.bx.first()) / frames          # pixels per frame
    vy = (tail.by.last() - tail.by.first()) / frames

    return pd.DataFrame({
        "start_frame": first.frame, "start_x": first.bx, "start_y": first.by,
        "end_frame": last.frame, "end_x": last.bx, "end_y": last.by,
        "width": last.x2 - last.x1, "vx": vx, "vy": vy,
    })


def find_links(ends):
    """All pairs (a, b, distance) where track b may continue track a."""
    pairs = []
    for a, ea in ends.iterrows():
        for b, eb in ends.iterrows():
            gap = eb.start_frame - ea.end_frame
            if not 0 < gap <= MAX_GAP:                    # b must start after a ends, but not too late
                continue
            px = ea.end_x + ea.vx * gap                       # where a would be, had it driven on
            py = ea.end_y + ea.vy * gap
            dist = np.hypot(px - eb.start_x, py - eb.start_y)
            if dist <= MAX_DIST_W * ea.width:
                pairs.append((a, b, dist))
    return pairs


def choose_links(pairs):
    """Closest pairs first; each track gets at most one successor and one predecessor."""
    successor, predecessor = {}, {}
    for a, b, dist in sorted(pairs, key=lambda p: p[2]):
        if a not in successor and b not in predecessor:
            successor[a] = b
            predecessor[b] = a
    return predecessor


def relabel(tracks, predecessor):
    """Every track in a chain a -> b -> c gets the id of the first track (a)."""
    root = {}
    for track_id in tracks.track_id.unique():
        r = track_id
        while r in predecessor:                               # walk back to the start of the chain
            r = predecessor[r]
        root[track_id] = r
    return tracks.assign(track_id=tracks.track_id.map(root))


def stitch(tracks):
    ends = track_ends(tracks)
    predecessor = choose_links(find_links(ends))
    return relabel(tracks, predecessor)


def main():
    for split in sys.argv[1:] or ["val"]:
        out = RUN.with_name(RUN.name + "_stitched") / split
        out.mkdir(parents=True, exist_ok=True)
        for cam in CAMS:
            tracks = pd.read_csv(RUN / split / f"{cam}.csv")
            stitched = stitch(tracks)
            stitched.to_csv(out / f"{cam}.csv", index=False)
            print(split, cam, tracks.track_id.nunique(), "->", stitched.track_id.nunique(), "tracks")


if __name__ == "__main__":
    main()