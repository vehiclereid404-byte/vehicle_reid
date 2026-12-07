# ByteTrack → OSNet → matching: integration check (Dec 6–7, 2026)

Status: **the parts connect, end to end on val, for two track runs:**
- ByteTrack on RF-DETR (Carina's run): §1–§5;
- ByteTrack on YOLOv9 every-frame detections (Abhi's boxes, Carina's tracker): §6b.

Neither is scored yet (§7).

Carina's ByteTrack val tracks are imported in the shared format, crops are cut from the real videos, the current
OSNet embeds them, and the matcher turns them into `global_ids.csv`.
First checked on 3 tracks of cam02 (§4), then run on all 320 val tracks of the 4 cameras (§5). The result is
**not scored** yet: there is no agreed IDF1 for predicted tracks (§7).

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
  and a few cannot be judged from one crop. The gt baseline also had 6 wrong of 41 links. A real number needs §7.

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

## 6. YOLOv9 files from Abhi (Dec 7, morning): sampled frames only

*Superseded by §6b: per-frame detections arrived later the same day. Kept as the record of the format and frame checks.*

What arrived, in `data/external/abhi_yolov9_2026-12-07/` (git-ignored; sizes and sha256 in `receipt.json`,
both checked):
- `vehicle_reid_yolov9.ipynb`: the Colab notebook. It was read as a document and not run. It trains YOLOv9c at
  1280 on branch `manual_detection` (Ultralytics, T4 GPU, up to 50 epochs, patience 10). Then `predict.py` writes
  predictions for the detection dataset images.
- `yolov9c_1280_run.zip`: weights (`best.pt`, `last.pt`), training plots, and `predictions/{train,val,test}.csv`.
  **Only `val.csv` was extracted**, to `yolov9c_1280_val/val.csv` (read-only). `test.csv` was not opened, and test
  metrics were not read.

**Format of `val.csv`:** `image,x1,y1,x2,y2,score` with `image = <cam>_<frame:06d>.jpg`.
- Boxes are in full-frame 4K pixels.
- `score` is the real detector confidence. Boxes go down to 0.001, because mAP needs them; the detection branch
  uses 0.5 as its working threshold.
- 17,563 boxes.
- **There are no track ids**, and only the sampled frames 1, 11, 21, …, 1341 are covered: 135 per camera (the
  detection dataset images).

**Why this cannot go into ReID / matching yet.** ReID and matching need tracks: one id per vehicle over consecutive
frames. YOLO boxes on every 10th frame are not tracks.
- Running ByteTrack on 1.5 fps input would not be the tuned tracker.
- The missing frames are not "frames without vehicles", and filling them by interpolation would invent boxes.
- So nothing was converted, tracked or interpolated.

**What was checked:** `src/tracking/check_sampled_detections.py`. It is an integration check, not a detector score.
- **Format: all pass.**
  - 4 cameras, frames 1–1341 in steps of 10, all inside the val window;
  - no duplicates, all coordinates finite;
  - positive sizes; no box outside the 3840 × 2160 image.
- **Same frame numbering and pixels as our tracks: yes.** YOLO boxes with score ≥ 0.5 were paired one to one
  (IoU ≥ 0.5) with the ByteTrack/RF-DETR boxes and with the gt boxes at the same frame, and at offsets −2..+2.
  - The box fit peaks at offset 0 on every camera.
  - Mean IoU at offset 0 vs ±1: against ByteTrack 0.91–0.93 vs 0.86–0.90; against gt 0.92–0.95 vs 0.80–0.83.
  - So frames are 1-based and boxes are 4K pixels, the same as the contract. gt was used only for this convention
    check.
- On the sampled frames, 87–91% of the ByteTrack boxes have a YOLO partner and 94–99% of the YOLO boxes (score ≥ 0.5)
  have a ByteTrack partner. This describes agreement between two detectors, not accuracy.

Reports: `reports/metrics/sampled_detections_check_yolov9c_1280_val_vs_bytetrack_on_rfdetr_medium_1280_val.json` and
`..._vs_gt.json`. Command:
```
python -m src.tracking.check_sampled_detections --src data/external/abhi_yolov9_2026-12-07/yolov9c_1280_val/val.csv \
    --tracks bytetrack_on_rfdetr_medium_1280_val --name sampled_detections_check_yolov9c_1280_val_vs_bytetrack_on_rfdetr_medium_1280_val
```

**To use YOLOv9 in the pipeline:**
1. YOLOv9 inference on **every frame** of the val window, 1–1350, all 4 cameras, on a GPU. The weights are in the
   zip. Output: `image,x1,y1,x2,y2,score` as now, or `frame,x1,y1,x2,y2,score` per camera.
2. ByteTrack on those boxes (Carina), written as `frame,track_id,x1,y1,x2,y2`, the same as the RF-DETR run.
3. Then our steps run unchanged: import, crops, embeddings, matching. That takes minutes on the laptop (§5).

## 6b. ByteTrack on YOLOv9 every-frame detections (Dec 7, afternoon): connected

**Detections from Abhi.** In `data/external/abhi_yolov9_2026-12-07/`, with sizes and sha256 in
`every_frame_receipt.json`; both checked.
- `every_frame_yolov9c_1280_val.zip` holds val only. `every_frame_yolov9c_1280.zip` also holds test.
- The 4 val CSVs are byte-identical in the two zips, checked by streaming them, without extracting the test entries.
- Only the val-only zip was extracted, to `yolov9c_1280_every_frame_val/` (read-only). Test was not read.

Format: `frame,x1,y1,x2,y2,score`, one CSV per camera. This is exactly the input of Carina's `tracking/track.py`
(`runs/<boxes>/every_frame/<split>/<cam>.csv`).

| Check | Result |
|---|---|
| Frames | 1–1350 on all 4 cameras, none missing |
| Rows (score ≥ 0.5) | cam01 32,486 (23,835), cam02 25,722 (19,787), cam03 28,002 (24,679), cam04 16,315 (14,314) |
| Duplicates, non-finite values, w/h ≤ 0, boxes outside 3840 × 2160 | 0 |
| Score | 0.1–0.98: real detector confidences; the low boxes are the ones ByteTrack's second matching step uses |
| Same as the sampled `val.csv` on its 135 frames (score ≥ 0.5) | 99.6–99.8% of boxes paired, mean IoU 0.99 |

**Tracking.** Carina's tracker was run on these boxes by Person 3 for the integration check, with Carina's tuned
settings unchanged. It still needs Carina's confirmation or her own re-run.
- Code: `origin/bytetrack` commit `aef1d3d`, copied with `git archive` into a temporary folder. Her branch was not
  changed.
- The only change was `tracking/settings.py` `BOXES = "yolov9c_1280"`, the same switch the detection notebook makes.
  `track.py` and `trackers/bytetrack.py` were unchanged, checked by sha256.
- Settings: MATCH 0.9, LOST 2 s, HIGH 0.5, LOW 0.1, NEW_TRACK 0.6.
- The split file in the temporary folder had **only the val row** (`val,1,1350`).
- Environment: a temporary venv with numpy, pandas and scipy (the project venv has no scipy). CPU, 9 s, 151 MB peak.
- A second run gave byte-identical CSVs.
- Raw output, read-only, with `provenance.json`: `data/external/bytetrack_on_yolov9c_1280/val/cam01..04.csv`
  (`frame,track_id,x1,y1,x2,y2`, the same format as the RF-DETR run).

**Our steps, unchanged code and checkpoint.** Each step ran as its own process on the CPU (2 threads, batch 4),
peak < 400 MB, no swap. Every output has a new name; nothing was overwritten.

| Step | Output | Result |
|---|---|---|
| Import (`import_xyxy`) | `outputs/tracks/bytetrack_on_yolov9c_1280_val/` + `import_report.json` | 104 / 48 / 91 / 52 tracks (295); frames 1–1350; 0 errors; round trips OK; boxes past the left/right edge counted, kept (1,364 / 117 / 235 / 149 rows) |
| Crops | `data/interim/track_crops_val_yolo_bytetrack/` | 2,293 crops for all 295 tracks; all on their box |
| Embeddings | `outputs/reid/osnet_x025_e1_val_all_bytetrack_on_yolov9c_1280_val/` | 295 × 512, 19 s; `reports/metrics/reid_embed_check_..._bytetrack_on_yolov9c_1280_val.json` all pass |
| Matching (not scored) | `outputs/matching/osnet_e1_time_t080_val_bytetrack_on_yolov9c_1280/` | 295 tracks → 254 global ids |

The three runs side by side. These are descriptions, not quality scores:

| | ByteTrack on YOLOv9 | ByteTrack on RF-DETR | gt tracks |
|---|---|---|---|
| Tracks (cam01 / 02 / 03 / 04) | 104 / 48 / 91 / 52 | 107 / 59 / 97 / 57 | 38 / 35 / 48 / 44 |
| Tracks → global ids | 295 → 254 | 320 → 273 | 165 → 124 |
| Linked pairs (cam01–02 / 02–03 / 03–04) | 41 (16 / 6 / 19) | 47 (20 / 6 / 21) | 41 (14 / 9 / 18) |
| Blocked by "one track per camera" | 35 | 40 | – |

- **A visual look, not a metric:** of the 16 weakest accepted pairs, at least 3 join different vehicles (a pickup
  with a van, a sedan with an SUV, a red SUV with a sedan); the rest look right.
- Both predicted runs still have about twice as many tracks as gt. Parked cars, broken tracks and false tracks
  account for this; the parked-car filter and a scorer are needed to say more.

Commands (after the tracker run):
```
python -m src.tracking.import_xyxy --src data/external/bytetrack_on_yolov9c_1280/val \
    --run bytetrack_on_yolov9c_1280_val --window val
python -m src.reid.cut_track_crops cam01 --window val --tracks-run bytetrack_on_yolov9c_1280_val \
    --raw-dir data/external/RoundaboutHD_videos/RoundaboutHD --out data/interim/track_crops_val_yolo_bytetrack
#   ... the same for cam02, cam03, cam04, one process each
python -m src.reid.embed_tracks --model src.reid.osnet:OSNet --weights models/reid/osnet/mac_epoch1_resume_01/best.pt \
    --index data/interim/track_crops_val_yolo_bytetrack/index.csv --run osnet_x025_e1_val_all \
    --tracks bytetrack_on_yolov9c_1280_val --batch 4 --device cpu --threads 2
python -m src.reid.check_track_embeddings --run osnet_x025_e1_val_all_bytetrack_on_yolov9c_1280_val \
    --index data/interim/track_crops_val_yolo_bytetrack/index.csv --tracks bytetrack_on_yolov9c_1280_val \
    --model src.reid.osnet:OSNet --weights models/reid/osnet/mac_epoch1_resume_01/best.pt --spot 5 --threads 2
# matching: as in §5, with 'bytetrack_on_yolov9c_1280_val', 'osnet_x025_e1_val_all_bytetrack_on_yolov9c_1280_val'
# and the run name 'osnet_e1_time_t080_val_bytetrack_on_yolov9c_1280'
```

## 7. Still needed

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
- **Abhi (YOLOv9):** ✅ per-frame val detections received and checked (§6b). Please send the exact command or
  notebook cell used for every-frame inference, so the run can be reproduced. Keep the test detections for the final
  run only.
- **Carina, for YOLOv9:** please confirm the tracker run in §6b (her code, unchanged settings), or re-run it with
  `BOXES = "yolov9c_1280"` and compare. The 4 CSV sha256 values are in
  `data/external/bytetrack_on_yolov9c_1280/provenance.json` and in the files themselves. Then put the run in DVC.
- **Data/evaluation:** agree on the predicted-box IDF1 protocol above. Also decide whether the 4 videos should be in
  DVC or on the shared drive: today they exist only inside `RoundaboutHD.zip`.
