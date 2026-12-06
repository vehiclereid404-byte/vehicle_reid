# ByteTrack (on RF-DETR) → OSNet → matching: integration check (Dec 6, 2026)

Status: **the parts connect, end to end on val.** Carina's ByteTrack val tracks are imported in the shared format,
crops are cut from the real videos, the current OSNet embeds them, and the matcher turns them into `global_ids.csv`.
First checked on 3 tracks of cam02 (§4), then run on all 320 val tracks of the 4 cameras (§5). The result is
**not scored** yet: there is no agreed IDF1 for predicted tracks (§6).

These tracks are **ByteTrack on RF-DETR Medium 1280 boxes**, not on YOLOv9. YOLOv9 tracks (Abhi) come later and go
through exactly the same steps.

## 1. What was imported, and where

| What | Where | Notes |
|---|---|---|
| Archive from Carina | `data/external/bytetrack_on_rfdetr_medium_1280.zip` (sha256 `a4dd7acd…6f2ddb`) | git-ignored. Holds `val/` and `test/`; **only `val/` was extracted**, test not opened |
| Original val CSVs | `data/external/bytetrack_on_rfdetr_medium_1280/val/cam01..04.csv` | read-only copies, unchanged: `frame,track_id,x1,y1,x2,y2` |
| Converted tracks (contract format) | `outputs/tracks/bytetrack_on_rfdetr_medium_1280_val/cam01..04.csv` + `import_report.json` | `frame,track_id,x,y,w,h,score,cls`; git-ignored |
| Converter | `src/tracking/import_xyxy.py` (tests: `tests/test_import_xyxy.py`) | new file in the tracking folder; for Carina to review/own |

Run name: `bytetrack_on_rfdetr_medium_1280_val`. It is one run per window because ByteTrack restarts its track ids in
every split, so val and test tracks must not share a table.

**Conversion:** `x = x1`, `y = y1`, `w = x2 - x1`, `h = y2 - y1`. Frame and track id are kept as they are.
- `score` is left **empty** (unknown). The source has no confidence, and nothing after tracking reads it. Crop
  cutting, embedding, matching, the parked-car rule and the masks use only frame, track id and box.
- `cls` = 2, the project's "vehicle" label (the RF-DETR model has one class, "vehicle"). It is a label, not a
  detector output.

## 2. Import checks (all passed)

| Camera | Rows | Tracks | Frames | Duplicates (frame, track) | Bad coordinates / sizes | Boxes reaching past the image edge |
|---|---|---|---|---|---|---|
| cam01 | 25,863 | 107 | 1–1350 | 0 | 0 | 894 (28 tracks, max 314 px) |
| cam02 | 21,468 | 59 | 1–1350 | 0 | 0 | 105 (17 tracks, max 100 px) |
| cam03 | 26,819 | 97 | 1–1350 | 0 | 0 | 232 (24 tracks, max 118 px) |
| cam04 | 15,765 | 57 | 1–1350 | 0 | 0 | 154 (23 tracks, max 840 px) |

- The track counts match Carina's numbers (107, 59, 97, 57). No row was dropped, clipped or renumbered. Each output
  file was read back and compared with its source (rows, ids, frames, boxes).
- **Boxes past the edge** are only on the left and right edges, where vehicles leave the picture: the tracker keeps
  predicting a box for a moment. They are kept unchanged. The crop cutter clips boxes to the image, and crops come
  from the middle of a track's life.
- Resolution: the video is 3840 × 2160, 15 fps, 9,000 frames (checked on cam02), the same as the contract.
- The number of predicted tracks need not match gt (gt val: 38, 35, 48, 44). Broken tracks, false tracks and parked
  cars all add tracks.

## 3. Images for predicted tracks

- The ReID dataset images belong to gt boxes only, so they are **not** used for predicted tracks, and gt ids are not
  used at all here.
- No video was on this Mac and no frames were extracted. The **original `RoundaboutHD.zip` (8.1 GB) does contain the
  4 videos** (cam01 2.26 GB, cam02 1.25 GB, cam03 1.95 GB, cam04 1.44 GB). It sits in the sibling project
  `../multi-camera-vehicle-re-identification-in-roundabouts/data/RoundaboutHD.zip`.
- The 4 videos were extracted one by one (cam02 first for the small check, then cam01, cam03, cam04; 12–18 s each,
  6.9 GB in total) to `data/external/RoundaboutHD_videos/RoundaboutHD/imagesc00N/video.mp4`. They are git-ignored and
  outside `data/raw`, so the DVC-tracked raw data is unchanged. All 4 are 3840 × 2160, 15 fps, 9,000 frames.
- Frame alignment checked: a gt box cut from this video differs from its ReID dataset image by 2.2–2.8 grey levels at
  the same frame, against 13–29 one frame off.

## 4. OSNet on real ByteTrack tracks (small check)

- `src/reid/cut_track_crops.py` now takes `--window`, `--tracks-run`, `--raw-dir`, `--out` and `--limit-tracks`;
  the old default, test window gt + BoT-SORT, still works but needs `--unlock-test`. No second pipeline: the same
  cutter, `embed_tracks` and checker as for gt tracks.
- cam02, the first 3 ByteTrack tracks: 24 crops (8 per track), 1 s, 388 MB peak memory. The crops show the right
  vehicles (a white van over time; an IMI concrete mixer).
- OSNet `models/reid/osnet/mac_epoch1_resume_01/best.pt` (unchanged), CPU, 2 threads, batch 4:
  `outputs/reid/osnet_x025_e1_val_bytetrack_on_rfdetr_medium_1280_val/cam02.npz` (3 tracks × 512).
- `src/reid/check_track_embeddings.py`: all checks pass, reported in
  `reports/metrics/reid_embed_check_osnet_x025_e1_val_bytetrack_on_rfdetr_medium_1280_val.json`:
  - schema and track ids equal the crop index;
  - every embedding is finite and has length 1;
  - every crop sits on its ByteTrack box (same camera, frame, track id; size of the clipped box);
  - recomputing from the crops gives the same embedding;
  - the save/load round trip gives identical arrays.
  The checker now uses the track run given with `--tracks` instead of always gt.
- Similarity between the 3 different vehicles: 0.32–0.56, well below the matching threshold of 0.80.

Commands:
```
python -m src.tracking.import_xyxy --src data/external/bytetrack_on_rfdetr_medium_1280/val \
    --run bytetrack_on_rfdetr_medium_1280_val --window val
python -m src.reid.cut_track_crops cam02 --window val --tracks-run bytetrack_on_rfdetr_medium_1280_val \
    --raw-dir data/external/RoundaboutHD_videos/RoundaboutHD --out data/interim/track_crops_val --limit-tracks 3
python -m src.reid.embed_tracks --model src.reid.osnet:OSNet --weights models/reid/osnet/mac_epoch1_resume_01/best.pt \
    --index data/interim/track_crops_val/index.csv --run osnet_x025_e1_val \
    --tracks bytetrack_on_rfdetr_medium_1280_val --batch 4 --device cpu --threads 2
python -m src.reid.check_track_embeddings --run osnet_x025_e1_val_bytetrack_on_rfdetr_medium_1280_val \
    --index data/interim/track_crops_val/index.csv --tracks bytetrack_on_rfdetr_medium_1280_val \
    --model src.reid.osnet:OSNet --weights models/reid/osnet/mac_epoch1_resume_01/best.pt --spot 3 --threads 2
```

## 5. Full val run: all 320 ByteTrack tracks

Same code, checkpoint and settings as above and as the gt baseline. Each step ran as its own short process on the
CPU (2 threads, batch 4). Peak memory was under 400 MB for every step, with no swap. Earlier results were not
overwritten: every output has a new name.

| Step | Output | Result |
|---|---|---|
| Crops | `data/interim/track_crops_val_bytetrack/` (git-ignored, 32 MB) | 2,483 crops for all 320 tracks (cam01 107 / 827, cam02 59 / 457, cam03 97 / 762, cam04 57 / 437); 3–4 s per camera |
| Embeddings | `outputs/reid/osnet_x025_e1_val_all_bytetrack_on_rfdetr_medium_1280_val/` | 320 tracks × 512, 18 s |
| Embedding checks | `reports/metrics/reid_embed_check_osnet_x025_e1_val_all_bytetrack_on_rfdetr_medium_1280_val.json` | all pass (5 spot tracks per camera recomputed exactly) |
| Matching | `outputs/matching/osnet_e1_time_t080_val_bytetrack_on_rfdetr_medium_1280/` (`global_ids.csv`, `decisions.csv`) | 320 tracks → 273 global ids |

Extra checks:
- **All 2,483 crops** sit on their ByteTrack box (same camera, frame, track id; size of the clipped box). The
  standard checker only samples a few tracks.
- The crops of the 3 tracks from §4 are identical, pixel for pixel, to the earlier check.
- A contact sheet of crops from all 4 cameras shows whole vehicles. Some far-away vehicles are small and blurred.

**Matching output (described, not scored).** `params.yaml` was not changed. The run called
`src.matching.run.run(...)` with the `matching.model` settings from `params.yaml` (threshold 0.80, travel-time
ranges from train) and `score=False`.

| | ByteTrack tracks | gt tracks (baseline, for scale) |
|---|---|---|
| Tracks → global ids | 320 → 273 | 165 → 124 |
| Linked pairs | 47 | 41 |
| cam01–cam02 / cam02–cam03 / cam03–cam04 | 20 / 6 / 21 | 14 / 9 / 18 |
| Groups of 3+ tracks | 0 | 0 |

- Similarity of the accepted pairs: 0.81–0.98.
- Rejected pairs:
  - 2,612 below the threshold;
  - 324 outside the travel-time range;
  - 40 because the other camera already had a track in the group. Many of these may be broken tracks of one
    vehicle.
- **A visual look, not a metric:** of the 16 weakest accepted pairs, at least 2 join clearly different vehicles,
  and a few cannot be judged from one crop. The gt baseline also had 6 wrong of 41 links. A real number needs §6.

Commands (after the import in §4):
```
python -m src.reid.cut_track_crops cam01 --window val --tracks-run bytetrack_on_rfdetr_medium_1280_val \
    --raw-dir data/external/RoundaboutHD_videos/RoundaboutHD --out data/interim/track_crops_val_bytetrack
#   ... the same for cam02, cam03, cam04, one process each
python -m src.reid.embed_tracks --model src.reid.osnet:OSNet --weights models/reid/osnet/mac_epoch1_resume_01/best.pt \
    --index data/interim/track_crops_val_bytetrack/index.csv --run osnet_x025_e1_val_all \
    --tracks bytetrack_on_rfdetr_medium_1280_val --batch 4 --device cpu --threads 2
python -m src.reid.check_track_embeddings --run osnet_x025_e1_val_all_bytetrack_on_rfdetr_medium_1280_val \
    --index data/interim/track_crops_val_bytetrack/index.csv --tracks bytetrack_on_rfdetr_medium_1280_val \
    --model src.reid.osnet:OSNet --weights models/reid/osnet/mac_epoch1_resume_01/best.pt --spot 5 --threads 2
python -c "from src.common.config import load_params; from src.matching.run import run; \
p = load_params()['matching']['model']; \
print(run('osnet_e1_time_t080_val_bytetrack_on_rfdetr_medium_1280', {'class': p['class'], 'args': p['args']}, \
'bytetrack_on_rfdetr_medium_1280_val', 'osnet_x025_e1_val_all_bytetrack_on_rfdetr_medium_1280_val', 'val', score=False)[0])"
```

## 6. Still needed

**Not built yet: scoring predicted tracks.** `src/evaluation/mtmc_eval.py` is for gt tracks only and refuses tracks
that are not gt tracks. It is not used on these tracks, and no IDF1 is reported for them. A protocol to agree with
data/evaluation:
- pair predicted and gt boxes per frame (IoU ≥ 0.5, one to one);
- count unpaired predicted boxes as false positives and unpaired gt boxes as misses;
- apply the parked-car filter and the masks to both sides, as in the contract.

**Broken tracks:** one vehicle in several ByteTrack tracks on one camera. The matcher allows only one track per
camera per vehicle, so we need a same-camera joining rule (no time overlap, short gap, very similar).

**From the team:**
- **Carina (ByteTrack):**
  - please review `src/tracking/import_xyxy.py`, or write `outputs/tracks/<run>/<cam>.csv` directly in the contract
    format;
  - confirm that boxes are full-frame 4K pixels with 1-based frames, and that track ids restart per split;
  - send the detector confidence per box, if ByteTrack keeps it;
  - put the run in DVC, and keep the test CSVs for the final run only.
- **Abhi (YOLOv9):** detections or tracks in the same contract format. They go through the same importer, cutter and
  embedding steps.
- **Data/evaluation:** agree on the predicted-box IDF1 protocol above. Also decide whether the 4 videos should be in
  DVC or on the shared drive: today they exist only inside `RoundaboutHD.zip`.
