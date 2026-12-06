"""Known-answer checks for the cross-camera IDF1 scorer and the appearance(+time) matcher."""
import itertools
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.mtmc_eval import check_window, fixed_gt_ids, id_scores, min_cost_assignment, score_matching
from src.matching.appearance_time import AppearanceTimeMatcher


class AssignmentTest(unittest.TestCase):
    def test_matches_brute_force(self):
        rng = np.random.default_rng(0)
        for shape in [(3, 3), (3, 5), (5, 3), (4, 4), (1, 4)]:
            c = rng.integers(0, 20, shape).astype(float)
            got = sum(c[r, k] for r, k in min_cost_assignment(c))
            n, m = shape
            if n <= m:
                best = min(sum(c[i, p[i]] for i in range(n)) for p in itertools.permutations(range(m), n))
            else:
                best = min(sum(c[p[j], j] for j in range(m)) for p in itertools.permutations(range(n), m))
            self.assertAlmostEqual(got, best)


    def test_matches_networkx_blossom(self):
        """Independent solver (Edmonds blossom, a different algorithm), larger and tied matrices than brute force."""
        try:
            import networkx as nx
        except ImportError:
            self.skipTest("networkx not installed")
        rng = np.random.default_rng(1)
        for trial in range(60):
            n, m = rng.integers(1, 12, 2)
            w = rng.integers(0, 4 if trial % 2 else 50, (n, m)).astype(float)   # many ties in odd trials
            g = nx.Graph()
            g.add_weighted_edges_from((("r", i), ("c", j), w[i, j]) for i in range(n) for j in range(m) if w[i, j] > 0)
            ref = sum(g[a][b]["weight"] for a, b in nx.max_weight_matching(g))
            got = sum(w[r, k] for r, k in min_cost_assignment(-w))
            self.assertAlmostEqual(got, ref)


def brute_force_idf1(gt, pred):
    """Reference IDF1 written independently: try every one-to-one map of gt ids to predicted ids (or to none)."""
    gt_u, pr_u = sorted(set(gt)), sorted({p for p in pred if p is not None})
    best = 0
    for k in range(min(len(gt_u), len(pr_u)) + 1):
        for gs in itertools.combinations(gt_u, k):
            for ps in itertools.permutations(pr_u, k):
                pair = dict(zip(gs, ps))
                best = max(best, sum(1 for g, p in zip(gt, pred) if p is not None and pair.get(g) == p))
    n_pred = sum(p is not None for p in pred)
    return 2 * best / (len(gt) + n_pred), best


class IdScoresTest(unittest.TestCase):
    def test_matches_brute_force_and_counts(self):
        rng = np.random.default_rng(2)
        for _ in range(300):
            n = int(rng.integers(1, 14))
            gt = list(rng.integers(0, 4, n))
            pred = [None if rng.random() < .15 else "p%d" % rng.integers(0, 4) for _ in range(n)]
            m = id_scores(gt, pred)
            ref, idtp = brute_force_idf1(gt, pred)
            self.assertAlmostEqual(m["IDF1"], ref)
            self.assertEqual(m["IDTP"], idtp)
            # every box counted once: gt boxes = IDTP + IDFN, predicted boxes = IDTP + IDFP
            self.assertEqual((m["IDTP"] + m["IDFN"], m["IDTP"] + m["IDFP"]), (n, sum(p is not None for p in pred)))

    def test_perfect(self):
        self.assertEqual(id_scores([1, 1, 2], ["a", "a", "b"])["IDF1"], 1.0)

    def test_false_merge(self):
        # gt 1 has 4 boxes, gt 2 has 2 boxes, all predicted as one id: IDTP 4, IDFP 2, IDFN 2 -> IDF1 = 8/12
        m = id_scores([1, 1, 1, 1, 2, 2], ["a"] * 6)
        self.assertEqual((m["IDTP"], m["IDFP"], m["IDFN"]), (4, 2, 2))
        self.assertAlmostEqual(m["IDF1"], 8 / 12)

    def test_split_identity(self):
        # gt 1 seen with 3 + 1 boxes under two ids: IDTP 3, IDFP 1, IDFN 1 -> 6/8
        self.assertAlmostEqual(id_scores([1, 1, 1, 1], ["a", "a", "a", "b"])["IDF1"], 6 / 8)

    def test_missing_prediction_is_false_negative(self):
        m = id_scores([1, 1, 2, 2], ["a", "a", None, None])
        self.assertEqual((m["IDTP"], m["IDFP"], m["IDFN"]), (2, 0, 2))
        self.assertAlmostEqual(m["IDF1"], 4 / 6)


def _tracks():
    """cam01 tracks 1, 2 and cam02 tracks 1, 2, 3; 2 boxes each, frames 1-2 (cam01) and 501-502 (cam02)."""
    t1 = pd.DataFrame({"frame": [1, 2, 1, 2], "track_id": [1, 1, 2, 2]})
    t2 = pd.DataFrame({"frame": [501, 502] * 3, "track_id": [1, 1, 2, 2, 3, 3]})
    return {"cam01": t1, "cam02": t2}


class ScoreMatchingTest(unittest.TestCase):
    def setUp(self):
        self.gt = pd.DataFrame({"cam": ["cam01", "cam01", "cam02", "cam02", "cam02"], "track_id": [1, 2, 1, 2, 3],
                                "global_id": [7, 8, 7, 8, 20003]})

    def test_gt_scores_one(self):
        m, err = score_matching(self.gt, _tracks(), self.gt, 1, 1000)
        self.assertEqual(m["IDF1"], 1.0)
        self.assertEqual((m["link_precision"], m["link_recall"]), (1.0, 1.0))
        self.assertTrue(err.empty)

    def test_window_cuts_boxes(self):
        m, _ = score_matching(self.gt.iloc[:2], _tracks(), self.gt, 1, 100)   # only cam01 is in frames 1-100
        self.assertEqual((m["gt_tracks"], m["IDF1"]), (2, 1.0))

    def test_singletons_and_swap(self):
        single = self.gt.assign(global_id=range(5))
        m, err = score_matching(single, _tracks(), self.gt, 1, 1000)
        # 10 boxes; 3 gt ids (7: 4 boxes, 8: 4, 20003: 2); best: 2 + 2 + 2 = 6 -> IDF1 = 12/20
        self.assertAlmostEqual(m["IDF1"], 0.6)
        self.assertEqual(m["link_recall"], 0.0)
        self.assertEqual(sorted(err.error), ["missed_link", "missed_link"])
        swapped = self.gt.assign(global_id=[7, 8, 8, 7, 20003])
        m, err = score_matching(swapped, _tracks(), self.gt, 1, 1000)
        self.assertAlmostEqual(m["IDF1"], 0.6)
        self.assertEqual(m["link_precision"], 0.0)
        self.assertEqual(sorted(err.error), ["false_merge"] * 2 + ["missed_link"] * 2)

    def test_duplicate_rows_raise(self):
        dup = pd.concat([self.gt, self.gt.iloc[[0]]])
        with self.assertRaisesRegex(ValueError, "prediction"):
            score_matching(dup, _tracks(), self.gt, 1, 1000)
        with self.assertRaisesRegex(ValueError, "gt ids"):
            score_matching(self.gt, _tracks(), dup, 1, 1000)
        tr = _tracks()
        tr["cam01"] = pd.concat([tr["cam01"], tr["cam01"].iloc[[0]]])
        with self.assertRaisesRegex(ValueError, "gt boxes"):
            score_matching(self.gt, tr, self.gt, 1, 1000)
        with self.assertRaisesRegex(ValueError, "missing global_id"):
            score_matching(self.gt.assign(global_id=[7, None, 7, 8, 20003]), _tracks(), self.gt, 1, 1000)

    def test_box_counts_are_gt_boxes(self):
        m, _ = score_matching(self.gt.assign(global_id=range(5)), _tracks(), self.gt, 1, 1000)
        self.assertEqual((m["gt_boxes"], m["pred_boxes"]), (10, 10))

    def test_missing_track_is_not_dropped(self):
        m, _ = score_matching(self.gt.iloc[:4], _tracks(), self.gt, 1, 1000)
        self.assertEqual((m["missing_tracks"], m["IDFN"]), (1, 2))
        self.assertLess(m["IDF1"], 1.0)


class GuardsTest(unittest.TestCase):
    def test_test_window_locked(self):
        with self.assertRaises(PermissionError):
            check_window("test")
        check_window("test", unlock_test=True)
        check_window("val")
        with self.assertRaises(PermissionError):            # the stage entry is locked before it reads anything
            from src.matching.run import run
            run("never_written", {"class": "x:y"}, "gt", "none", "test")

    def test_fixed_ids_view(self):
        g = pd.DataFrame({"cam": ["cam03", "cam03", "cam04", "cam02", "cam01"], "track_id": [526, 78, 81, 356, 1],
                          "global_id": [644, 644, 644, 161, 5]})
        f = fixed_gt_ids(g)
        self.assertEqual(list(f.global_id), [87, 644, 87, 78, 5])
        self.assertEqual(list(g.global_id), [644, 644, 644, 161, 5])   # input unchanged


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


class MatcherTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.windows = Path(self.tmp.name) / "w.json"
        pairs = {f"{a}->{b}": {"lo": 300, "hi": 700} for a, b in itertools.permutations(["cam01", "cam02", "cam03"], 2)}
        self.windows.write_text(json.dumps({"fps": 15, "pairs": pairs}))

    def tearDown(self):
        self.tmp.cleanup()

    def tracks(self, spans):
        return {cam: pd.DataFrame([(f, t) for t, (a, b) in d.items() for f in (a, b)], columns=["frame", "track_id"])
                for cam, d in spans.items()}

    def m(self, **kw):
        return AppearanceTimeMatcher(windows=self.windows, **kw)

    def test_pair_unmatched_and_no_embedding(self):
        tr = self.tracks({"cam01": {1: (1, 10), 2: (1, 10), 9: (1, 10)}, "cam02": {5: (500, 510)}})
        emb = {"cam01": (np.array([1, 2]), _unit([[1, 0, 0], [0, 1, 0]])), "cam02": (np.array([5]), _unit([[1, .1, 0]]))}
        m = self.m(sim_threshold=0.9)
        out = m.match(tr, emb).set_index(["cam", "track_id"]).global_id
        self.assertEqual(out[("cam01", 1)], out[("cam02", 5)])
        self.assertEqual(out.nunique(), 3)                               # 2 and 9 alone
        self.assertIn("no_embedding", set(m.decisions.reason))

    def test_time_gate(self):
        tr = self.tracks({"cam01": {1: (1, 10)}, "cam02": {5: (100, 110)}})  # gap 90 frames < 300
        emb = {"cam01": (np.array([1]), _unit([[1, 0]])), "cam02": (np.array([5]), _unit([[1, 0]]))}
        self.assertEqual(self.m(use_time=True).match(tr, emb).global_id.nunique(), 2)
        self.assertEqual(self.m(use_time=False).match(tr, emb).global_id.nunique(), 1)

    def test_no_same_camera_merge(self):
        tr = self.tracks({"cam01": {1: (1, 10), 2: (20, 30)}, "cam02": {5: (500, 510)}})
        e = _unit([[1, 0]])
        emb = {"cam01": (np.array([1, 2]), np.vstack([e, e])), "cam02": (np.array([5]), e)}
        m = self.m(sim_threshold=0.5)
        out = m.match(tr, emb)
        self.assertEqual(out.global_id.nunique(), 2)
        self.assertIn("camera_conflict", set(m.decisions.reason))

    def test_no_transitive_chaining(self):
        # A~B 0.95, B~C 0.95, A~C 0.81 < 0.9: only one of the pairs may merge.
        a, b = np.array([1, 0]), np.array([np.cos(.32), np.sin(.32)])
        c = np.array([np.cos(.64), np.sin(.64)])
        tr = self.tracks({"cam01": {1: (1, 10)}, "cam02": {1: (400, 410)}, "cam03": {1: (800, 810)}})
        emb = {k: (np.array([1]), _unit([v])) for k, v in zip(["cam01", "cam02", "cam03"], [a, b, c])}
        m = self.m(sim_threshold=0.9, use_time=False)
        out = m.match(tr, emb)
        self.assertEqual(out.global_id.nunique(), 2)
        self.assertIn("group_low_similarity", set(m.decisions.reason))

    def test_group_time_conflict(self):
        # cam01 1 and cam03 1 are only 790 frames apart > 700: each fits cam02, but not together.
        tr = self.tracks({"cam01": {1: (1, 10)}, "cam02": {1: (400, 410)}, "cam03": {1: (800, 810)}})
        e = _unit([[1, 0]])
        emb = {k: (np.array([1]), e) for k in ["cam01", "cam02", "cam03"]}
        m = self.m(sim_threshold=0.9)
        self.assertEqual(m.match(tr, emb).global_id.nunique(), 2)
        self.assertIn("group_time_conflict", set(m.decisions.reason))

    def test_deterministic(self):
        rng = np.random.default_rng(1)
        tr = self.tracks({c: {t: (s + 30 * t, s + 30 * t + 20) for t in range(1, 6)}
                          for c, s in [("cam01", 1), ("cam02", 450), ("cam03", 900)]})
        emb = {c: (np.arange(1, 6), _unit(rng.normal(size=(5, 8)))) for c in tr}
        outs = [self.m(sim_threshold=0.0).match(tr, emb) for _ in range(2)]
        pd.testing.assert_frame_equal(outs[0], outs[1])


if __name__ == "__main__":
    unittest.main()
