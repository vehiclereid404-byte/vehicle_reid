"""ByteTrack: follows each car from frame to frame using only the boxes (no appearance / ReID).
A trimmed copy of the original code, https://github.com/ifzhang/ByteTrack (yolox/tracker/byte_tracker.py,
kalman_filter.py, matching.py, basetrack.py), with numpy/scipy instead of the packages lap and cython_bbox.
Same two functions as botsort.py, so it plugs into tracking/track.py: set TRACKER = "bytetrack" in settings.py.

How it works, every frame:
  1. predict where every car should be now (a Kalman filter: centre, aspect ratio, height + their speeds)
  2. match the sure boxes (score > HIGH) to those predictions, by overlap x score
  3. match the unsure boxes (LOW..HIGH) to cars still unmatched; this is ByteTrack's main idea:
     a car the detector is unsure about (half hidden, far away) is kept instead of lost
  4. a car with no box is "lost"; it is forgotten after LOST_SECONDS
  5. a sure box (score >= NEW_TRACK) with no car becomes a new car; it is only reported once it is
     seen a second time (or if it appears in the very first frame)

Differences to botsort.py (motion-only BoT-SORT): the Kalman filter follows the aspect ratio and height
instead of width and height, and only confirmed cars are returned. The settings below are not ByteTrack's defaults,
but a tuned version.

MIT License, Copyright (c) 2021 Yifu Zhang. Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files (the "Software"), to deal in the Software without
restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to
the following conditions: The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""
import numpy as np
import scipy.linalg
from scipy.optimize import linear_sum_assignment

FPS = 15                # frames per second of the videos
HIGH = 0.5              # boxes surer than this are matched first (ByteTrack: track_thresh)
LOW = 0.1               # boxes below this are ignored
NEW_TRACK = 0.6         # a box must be at least this sure to start a new car (ByteTrack: track_thresh + 0.1)
MATCH = 0.9             # first matching: largest allowed distance (1 - overlap x score) (ByteTrack: match_thresh)
LOST_SECONDS = 2.0      # how long a car without a box is remembered (original: 30 frames at 30 fps)
SHOW_NEW = False        # True: report a new car from its first frame (like botsort.py); original: from its second

TRACKED, LOST, REMOVED = "tracked", "lost", "removed"


class KalmanFilter:
    """Constant-speed model of a box: centre x, y, aspect ratio (w / h), height, and their speeds."""

    def __init__(self):
        self.motion = np.eye(8)
        self.motion[:4, 4:] = np.eye(4)            # next position = position + speed
        self.observe = np.eye(4, 8)                # we only see the position, not the speed
        self.w_pos, self.w_vel = 1 / 20, 1 / 160   # how much position and speed may change (relative to height)

    def initiate(self, xyah):
        h = xyah[3]
        std = [2 * self.w_pos * h, 2 * self.w_pos * h, 1e-2, 2 * self.w_pos * h,
               10 * self.w_vel * h, 10 * self.w_vel * h, 1e-5, 10 * self.w_vel * h]
        return np.r_[xyah, np.zeros(4)], np.diag(np.square(std))

    def predict(self, mean, cov):
        h = mean[3]
        std = [self.w_pos * h, self.w_pos * h, 1e-2, self.w_pos * h,
               self.w_vel * h, self.w_vel * h, 1e-5, self.w_vel * h]
        return self.motion @ mean, self.motion @ cov @ self.motion.T + np.diag(np.square(std))

    def update(self, mean, cov, xyah):
        h = mean[3]
        std = [self.w_pos * h, self.w_pos * h, 1e-1, self.w_pos * h]
        projected_mean = self.observe @ mean
        projected_cov = self.observe @ cov @ self.observe.T + np.diag(np.square(std))
        factor = scipy.linalg.cho_factor(projected_cov, lower=True, check_finite=False)
        gain = scipy.linalg.cho_solve(factor, (cov @ self.observe.T).T, check_finite=False).T
        return mean + (xyah - projected_mean) @ gain.T, cov - gain @ projected_cov @ gain.T


KALMAN = KalmanFilter()


def to_xyah(box):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, w / h, h])


class Track:
    """One car: a box, and once followed, its Kalman state."""

    def __init__(self, box, score):
        self.box, self.score = np.asarray(box, dtype=float), score
        self.mean = self.cov = None
        self.state, self.confirmed = TRACKED, False
        self.id = self.start = self.last = 0

    @property
    def x1y1x2y2(self):
        if self.mean is None:
            return self.box.copy()
        x, y, a, h = self.mean[:4]
        w = a * h
        return np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2])

    def start_new(self, track_id, frame):
        self.id, self.start, self.last = track_id, frame, frame
        self.mean, self.cov = KALMAN.initiate(to_xyah(self.box))
        self.state, self.confirmed = TRACKED, frame == 1

    def predict(self):
        mean = self.mean.copy()
        if self.state != TRACKED:
            mean[7] = 0                            # a lost car keeps moving but stops growing or shrinking
        self.mean, self.cov = KALMAN.predict(mean, self.cov)

    def follow(self, box, frame):
        self.mean, self.cov = KALMAN.update(self.mean, self.cov, to_xyah(box.box))
        self.state, self.confirmed, self.last, self.score = TRACKED, True, frame, box.score


def overlaps(a, b):
    """Overlap (shared area / combined area) of every box in a with every box in b."""
    a, b = np.reshape(a, (-1, 4)), np.reshape(b, (-1, 4))
    w = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    h = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return w * h / (area_a[:, None] + area_b[None, :] - w * h)


def distance(tracks, boxes, use_score=False):
    """1 - overlap between cars and boxes; with use_score, unsure boxes count as further away."""
    d = 1 - overlaps([t.x1y1x2y2 for t in tracks], [b.box for b in boxes])
    if use_score and d.size:
        d = 1 - (1 - d) * np.array([b.score for b in boxes])[None, :]
    return d


def assign(cost, limit):
    """Best one-to-one pairing of rows and columns; pairs that cost more than limit are not allowed.
    Returns the pairs, the unpaired rows and the unpaired columns."""
    if cost.size == 0:
        return [], list(range(cost.shape[0])), list(range(cost.shape[1]))
    rows, cols = linear_sum_assignment(np.where(cost > limit, 1e6, cost))
    pairs = [(r, c) for r, c in zip(rows, cols) if cost[r, c] <= limit]
    paired_rows, paired_cols = {r for r, _ in pairs}, {c for _, c in pairs}
    return (pairs, [r for r in range(cost.shape[0]) if r not in paired_rows],
            [c for c in range(cost.shape[1]) if c not in paired_cols])


class ByteTrack:
    def __init__(self):
        self.tracked, self.lost = [], []           # cars followed now; cars without a box for a while
        self.frame = self.last_id = 0
        self.max_lost = int(FPS * LOST_SECONDS)

    def update(self, boxes):
        self.frame += 1
        boxes = np.asarray(boxes, dtype=float).reshape(-1, 5)
        boxes = boxes[boxes[:, 4] > LOW]
        sure = [Track(b[:4], b[4]) for b in boxes if b[4] > HIGH]
        unsure = [Track(b[:4], b[4]) for b in boxes if b[4] <= HIGH]

        unconfirmed = [t for t in self.tracked if not t.confirmed]     # seen in one frame only so far
        pool = merge([t for t in self.tracked if t.confirmed], self.lost)
        for t in pool:
            t.predict()

        # 1. match the sure boxes to the cars (followed and lost ones)
        followed, lost = [], []
        pairs, free_cars, free_boxes = assign(distance(pool, sure, use_score=True), MATCH)
        for i, j in pairs:
            pool[i].follow(sure[j], self.frame)
            followed.append(pool[i])

        # 2. match the unsure boxes to cars that were followed last frame and are still unmatched
        waiting = [pool[i] for i in free_cars if pool[i].state == TRACKED]
        pairs, still_free, _ = assign(distance(waiting, unsure), 0.5)
        for i, j in pairs:
            waiting[i].follow(unsure[j], self.frame)
            followed.append(waiting[i])
        for i in still_free:
            waiting[i].state = LOST
            lost.append(waiting[i])

        # 3. cars seen only once: confirm them with a leftover sure box, or drop them
        left = [sure[j] for j in free_boxes]
        pairs, dropped, free_boxes = assign(distance(unconfirmed, left, use_score=True), 0.7)
        for i, j in pairs:
            unconfirmed[i].follow(left[j], self.frame)
            followed.append(unconfirmed[i])
        for i in dropped:
            unconfirmed[i].state = REMOVED

        # 4. a sure box nobody claimed starts a new car
        for j in free_boxes:
            if left[j].score >= NEW_TRACK:
                self.last_id += 1
                left[j].start_new(self.last_id, self.frame)
                followed.append(left[j])

        # 5. forget cars lost for too long, then tidy the lists
        for t in self.lost:
            if self.frame - t.last > self.max_lost:
                t.state = REMOVED
        self.tracked = merge([t for t in self.tracked if t.state == TRACKED], followed)
        self.lost = [t for t in merge(self.lost, lost) if t.state == LOST and t not in self.tracked]
        self.tracked, self.lost = remove_duplicates(self.tracked, self.lost)
        return [t for t in self.tracked if t.confirmed or SHOW_NEW]    # by default only cars seen at least twice


def merge(a, b):
    """The cars of a and b, each once."""
    ids = {t.id for t in a}
    return a + [t for t in b if t.id not in ids]


def remove_duplicates(tracked, lost):
    """A followed car and a lost car on almost the same box: keep the one followed for longer."""
    close = np.argwhere(1 - overlaps([t.x1y1x2y2 for t in tracked], [t.x1y1x2y2 for t in lost]) < 0.15)
    drop_tracked, drop_lost = set(), set()
    for p, q in close:
        if tracked[p].last - tracked[p].start > lost[q].last - lost[q].start:
            drop_lost.add(q)
        else:
            drop_tracked.add(p)
    return ([t for i, t in enumerate(tracked) if i not in drop_tracked],
            [t for i, t in enumerate(lost) if i not in drop_lost])


def new():
    return ByteTrack()


def update(tracker, boxes):
    return [(t.id, *t.x1y1x2y2) for t in tracker.update(boxes)]
