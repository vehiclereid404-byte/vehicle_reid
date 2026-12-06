"""Baseline cross-camera matcher: track-embedding similarity, optionally gated by camera-pair travel-time windows.

Algorithm (deterministic, greedy, complete-link):
1. Every track starts as its own group. Tracks without an embedding stay alone (reason `no_embedding`).
2. Candidate pairs = two tracks on different cameras. Score = cosine similarity of their unit-length embeddings.
   In time mode, a pair is compatible only if the exit->entry gap (later.first - earlier.last, frames) lies in the
   window of that ordered camera pair (src/matching/travel_times.py, fitted on the train window).
3. Pairs are visited from the highest similarity down (ties broken by cam/track id). A pair below the threshold
   stops the loop. Two groups merge only if the merged group still
   - has at most one track per camera (no same-camera merge: overlapping or fragmented tracks are not joined), and
   - every cross-camera pair inside it has similarity >= threshold, and (time mode) is time-compatible.
   So a chain A~B, B~C does not pull A and C together unless A~C passes as well (no transitive chaining).
4. Groups are numbered 1..N by (earliest first frame, cam, track id).

Limits: greedy, not a global optimum; one threshold for every camera pair; the complete-link rule can keep apart a
true 3-4 camera group whose end cameras look different; same-camera fragments of one vehicle stay separate.
No gt identity is read here.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config import ROOT
from src.matching.base import Matcher


class AppearanceTimeMatcher(Matcher):
    def __init__(self, sim_threshold: float = 0.8, use_time: bool = True,
                 windows: str | Path = "models/matching/travel_times_train.json", report_margin: float = 0.1):
        self.sim_threshold = float(sim_threshold)
        self.use_time = bool(use_time)
        self.report_margin = float(report_margin)
        prior = json.loads((ROOT / windows).read_text())
        self.fps = prior["fps"]
        self.windows = {tuple(k.split("->")): (v["lo"], v["hi"]) for k, v in prior["pairs"].items()}
        self.decisions = pd.DataFrame()

    def _gap(self, a, b):
        """Ordered (earlier, later) by first frame; gap = later.first - earlier.last; time_ok against the window."""
        e, l = (a, b) if (a["first"], a["last"]) <= (b["first"], b["last"]) else (b, a)
        gap = l["first"] - e["last"]
        lo, hi = self.windows.get((e["cam"], l["cam"]), (np.inf, -np.inf))
        return e, l, int(gap), bool(lo <= gap <= hi)

    def match(self, tracks, embeddings):
        # 1. One row per track: cam, track_id, first/last frame, embedding row (or none).
        rows = []
        for cam in sorted(tracks):
            t = tracks[cam]
            span = t.groupby("track_id").frame.agg(["min", "max"])
            ids, emb = embeddings.get(cam, (np.empty(0, int), np.empty((0, 0), np.float32)))
            where = {int(i): k for k, i in enumerate(ids)}
            unknown = set(map(int, ids)) - set(map(int, span.index))
            if unknown:
                raise ValueError(f"{cam}: embeddings for tracks not in the tracks table: {sorted(unknown)[:5]}")
            for track_id, (first, last) in span.iterrows():
                k = where.get(int(track_id))
                rows.append({"cam": cam, "track_id": int(track_id), "first": int(first), "last": int(last),
                             "emb": None if k is None else np.asarray(emb[k], dtype=np.float64)})
        n = len(rows)
        has = np.array([r["emb"] is not None for r in rows])
        sim = np.full((n, n), np.nan)
        if has.any():
            E = np.stack([r["emb"] for r in rows if r["emb"] is not None])
            if not np.isfinite(E).all() or np.abs(np.linalg.norm(E, axis=1) - 1).max() > 1e-4:
                raise ValueError("Embeddings must be finite and L2-normalised")
            idx = np.flatnonzero(has)
            sim[np.ix_(idx, idx)] = E @ E.T

        # 2. Candidate pairs on different cameras, highest similarity first, deterministic tie-break.
        cams = np.array([r["cam"] for r in rows])
        cand = [(sim[i, j], i, j) for i in range(n) for j in range(i + 1, n)
                if has[i] and has[j] and cams[i] != cams[j]]
        key = lambda c: (-c[0], rows[c[1]]["cam"], rows[c[1]]["track_id"], rows[c[2]]["cam"], rows[c[2]]["track_id"])
        cand.sort(key=key)
        time_ok = {}
        group = list(range(n))
        members = {i: [i] for i in range(n)}
        log = []
        floor = self.sim_threshold - self.report_margin
        for s, i, j in cand:
            if s < floor:
                break
            e, l, gap, ok = self._gap(rows[i], rows[j])
            time_ok[(i, j)] = ok
            if s < self.sim_threshold:
                decision, reason = "rejected", "below_threshold"
            elif self.use_time and not ok:
                decision, reason = "rejected", "time_window"
            elif group[i] == group[j]:
                decision, reason = "accepted", "already_grouped"
            else:
                merged = members[group[i]] + members[group[j]]
                mcams = [cams[k] for k in merged]
                decision, reason = "accepted", "merged"
                if len(set(mcams)) < len(mcams):
                    decision, reason = "rejected", "camera_conflict"
                else:
                    for a in members[group[i]]:
                        for b in members[group[j]]:
                            if sim[a, b] < self.sim_threshold:
                                decision, reason = "rejected", "group_low_similarity"
                            elif self.use_time and not self._gap(rows[a], rows[b])[3]:
                                decision, reason = "rejected", "group_time_conflict"
                            if decision == "rejected":
                                break
                        if decision == "rejected":
                            break
                if decision == "accepted":
                    keep, drop = sorted((group[i], group[j]))
                    for k in members.pop(drop):
                        group[k] = keep
                        members[keep].append(k)
            log.append({"cam_a": e["cam"], "track_a": e["track_id"], "cam_b": l["cam"], "track_b": l["track_id"],
                        "similarity": round(float(s), 4), "gap_frames": gap, "gap_s": round(gap / self.fps, 1),
                        "time_ok": ok, "decision": decision, "reason": reason})
        for k in np.flatnonzero(~has):
            log.append({"cam_a": rows[k]["cam"], "track_a": rows[k]["track_id"], "cam_b": None, "track_b": None,
                        "similarity": None, "gap_frames": None, "gap_s": None, "time_ok": None,
                        "decision": "single", "reason": "no_embedding"})
        self.decisions = pd.DataFrame(log)

        # 3. Number groups deterministically.
        order = sorted(members, key=lambda g: min((rows[k]["first"], rows[k]["cam"], rows[k]["track_id"]) for k in members[g]))
        gid = {g: n_ + 1 for n_, g in enumerate(order)}
        return pd.DataFrame([{"cam": r["cam"], "track_id": r["track_id"], "global_id": gid[group[k]]}
                             for k, r in enumerate(rows)])
