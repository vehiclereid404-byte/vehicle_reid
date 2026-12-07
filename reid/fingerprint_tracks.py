"""One fingerprint per track, for matching: PHOTOS photos cut from the video, spread over the time the car is in view,
made into fingerprints by the ReID model in settings.py, and averaged. For example
    python reid/fingerprint_tracks.py labels val                     the perfect tracks of the answer key
    python reid/fingerprint_tracks.py <tracking run> val test        the tracks of a tracking run
-> runs/<run>/tracks/<tracks>/<split>.npz: cam, track_id, fingerprint (one row per track)."""
import importlib
import sys
import time

import cv2
import numpy as np
import pandas as pd
import truststore
from PIL import Image
from settings import MODEL, ROOT, RUN

CAMS = ["cam01", "cam02", "cam03", "cam04"]
SPLITS = pd.read_csv(ROOT / "dataset" / "splits.csv").set_index("split")    # first_frame, last_frame of each split
PHOTOS = 10                                        # photos per track
BATCH = 32


def load_tracks(tracks, cam, split):
    """One camera's tracks in a split: frame, track_id, x1, y1, x2, y2 (4K pixels)."""
    first, last = SPLITS.loc[split]
    if tracks == "labels":
        t = pd.read_csv(ROOT / "dataset" / "tracking" / f"{cam}.csv")
        t = t[(t.frame >= first) & (t.frame <= last)]
        return pd.DataFrame({"frame": t.frame, "track_id": t.track_id,
                             "x1": t.x, "y1": t.y, "x2": t.x + t.w, "y2": t.y + t.h})
    return pd.read_csv(ROOT / "runs" / tracks / split / f"{cam}.csv")


def pick(track):
    """PHOTOS boxes of one track, spread evenly from its first to its last frame (all of them if it has fewer)."""
    return track.iloc[np.unique(np.linspace(0, len(track) - 1, PHOTOS).round().astype(int))]


def cut_photos(cam, boxes):
    """Cuts the boxes (frame, x1, y1, x2, y2; sorted by frame) out of the camera's video: one photo per box.
    The video is read in order from frame 1, as in detection/predict_video.py."""
    video = cv2.VideoCapture(str(ROOT / "videos" / f"{cam}.mp4"))
    photos, now = [], 0                            # now: the number of the last frame read (frame 1 is the first)
    for b in boxes.itertuples():
        while now < b.frame - 1:
            video.grab()                           # move on without converting the picture: faster
            now += 1
        if now < b.frame:
            ok, picture = video.read()
            now += 1
        height, width = picture.shape[:2]
        x1, y1 = max(int(b.x1), 0), max(int(b.y1), 0)
        x2, y2 = min(int(b.x2), width), min(int(b.y2), height)
        photos.append(Image.fromarray(cv2.cvtColor(picture[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)))
    video.release()
    return photos


def main():
    tracks, splits = sys.argv[1], sys.argv[2:] or ["val"]
    truststore.inject_into_ssl()                   # the university proxy re-signs web traffic (weights download)
    model_file = importlib.import_module(f"models.{MODEL}")
    model = model_file.load(RUN)
    out = RUN / "tracks" / tracks
    out.mkdir(parents=True, exist_ok=True)
    for split in splits:
        rows = []
        for cam in CAMS:
            start = time.time()
            boxes = load_tracks(tracks, cam, split).sort_values(["track_id", "frame"])
            boxes = pd.concat(pick(t) for _, t in boxes.groupby("track_id")).sort_values("frame")
            photos = cut_photos(cam, boxes)
            prints = []
            for i in range(0, len(photos), BATCH):
                part = photos[i:i + BATCH]
                prints.append(model_file.fingerprints(model, part, [int(cam[3:]) - 1] * len(part)))   # cam01 -> 0
            prints = np.concatenate(prints)
            prints /= np.linalg.norm(prints, axis=1, keepdims=True)           # every photo counts the same
            mean = pd.DataFrame(prints).groupby(boxes.track_id.to_numpy()).mean()
            rows.append((cam, mean))
            print(f"{split} {cam}: {len(mean)} tracks, {len(photos)} photos, {(time.time() - start) / 60:.1f} min",
                  flush=True)
        np.savez(out / f"{split}.npz", cam=np.concatenate([[cam] * len(m) for cam, m in rows]),
                 track_id=np.concatenate([m.index.to_numpy() for _, m in rows]),
                 fingerprint=np.concatenate([m.to_numpy() for _, m in rows]))
        print(split, "done:", out / f"{split}.npz")


if __name__ == "__main__":
    main()
