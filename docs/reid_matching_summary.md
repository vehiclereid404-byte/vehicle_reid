# Person 3: ReID + cross-camera matching (OSNet). What we did, results, next steps

Status on Dec 6, 2026. Branch `reid/osnet-cross-camera`. Plain-language summary; technical details are linked at the end.

## 1. The task

Our part of the pipeline is step 3:

```
videos → detection (YOLOv9) → tracking (ByteTrack) → ReID (OSNet) + cross-camera matching → OD matrix
                                                     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
```

- **ReID**: turn each vehicle track into a short "fingerprint", a list of 512 numbers. The same vehicle seen by two
  cameras should get similar fingerprints.
- **Matching**: use the fingerprints and the travel time between cameras to decide which tracks on different cameras
  are the same vehicle. Each vehicle gets one `global_id`.

The task (from the project plan):
- start from the ReID train crops;
- train OSNet at 256 wide × 128 high;
- match tracks across cameras with fingerprints plus travel times;
- deliver `outputs/reid/.../*.npz`, `outputs/matching/.../global_ids.csv` and their scores.

## 2. What we built

| Step | What it does | Status |
|---|---|---|
| 1. Train OSNet | OSNet x0.25 (torchreid code, MIT licence) trained on the ReID train crops. One full epoch, on a laptop CPU, in short safe segments of about 1.5 min each. Then 20 epochs on a Colab T4 GPU (Dec 7) | ✅ done |
| 2. Track fingerprints | For each track, take up to 8 crops spread over its life, embed each crop, and average them into one fingerprint per track | ✅ done for the val window |
| 3. Travel-time model | From the train part of the video: how long vehicles take between each pair of cameras. This gives an allowed time range per camera pair | ✅ done |
| 4. Matching | Join tracks on different cameras when their fingerprints are similar enough **and** the travel time fits | ✅ done |
| 5. Scoring | A new scorer for cross-camera IDF1, plus checks that it counts correctly | ✅ done (gt tracks) |
| 6. ByteTrack tracks | ByteTrack val tracks on RF-DETR and on YOLOv9 boxes imported, crops cut from the videos, embedded and matched | ✅ runs on val; ⏳ not scored yet |

### How matching works

1. Every track starts as its own vehicle.
2. For every pair of tracks on different cameras we compute a similarity (0 = unlike, 1 = identical fingerprint).
3. A pair is only allowed if the time between leaving one camera and entering the other is in the normal range for
   that camera pair. Between neighbouring cameras that is about 20–78 s, with typical values of 30, 48 and 41 s.
4. Pairs are joined from most similar to least similar, down to a similarity of 0.80.
5. Three safety rules:
   - one vehicle can have at most one track per camera;
   - every pair inside a vehicle group must be similar enough and fit in time, so there are no chain mistakes like
     "A looks like B, B looks like C, so A = C";
   - a track may stay alone if nothing fits.
6. The result is the same every time it runs.

## 3. Results (validation window: the first 90 seconds of video, all 4 cameras)

**ReID model (OSNet, 1 epoch):**

| Test | mAP | Rank-1 |
|---|---|---|
| Crop level, ReID val split | 0.638 | 82.5% |
| Track level, val window, other cameras only | 0.889 | 83.8% |

Rank-1 is how often the most similar candidate is the right vehicle.

**Matching (ground-truth tracks, 165 tracks, 33,844 boxes):**

| Method | Cross-camera IDF1 | Wrong joins | Missed joins |
|---|---|---|---|
| No matching at all (every track alone) | 0.806 | 0 | 40 |
| Fingerprints only (best threshold) | 0.915 | 11 | 9 |
| **Fingerprints + travel time (our baseline)** | **0.965** | 6 | 5 |
| Perfect answer | 1.000 | 0 | 0 |

- IDF1 measures how often each box carries the right vehicle id across all cameras (1 = perfect).
- The baseline joined 41 pairs of tracks and left 83 tracks alone; 165 tracks became 124 vehicles.
- Of the joined pairs, 85% are right (35 of 41). Of the true pairs, 88% are found (35 of 40).
- **Travel time is the key**: fingerprints alone join many look-alike vehicles that could not have made the trip in
  that time.
- The no-matching score is already high (0.806) because most vehicles in this short window are seen by one camera only.

**Important:** the threshold 0.80 was chosen on this same validation window, so these are development numbers. The
fair final numbers come from the test window, which we have not opened yet on purpose.

### Update Dec 7: OSNet trained 20 epochs on Colab

Same model (OSNet x0.25), same ReID split (`crops.csv` sha256 `fe882b00…`), trained from the ImageNet weights for
20 epochs on a Colab T4 (8 identities × 4 crops, cosine schedule, about 75 min). Checkpoint:
`models/reid/osnet/osnet_x025_colab_e20/best.pt` (epoch 20, sha256 `db9b9617…60eb`). The 1-epoch model is unchanged.
`params.yaml` now points at this model (run `osnet_e20_time_t080_val`).

| Val, same window and scorer | 1 epoch | **20 epochs** |
|---|---|---|
| ReID crop mAP / Rank-1 | 0.638 / 82.5% | **0.845 / 90.0%** |
| Matching IDF1, fingerprints only (best threshold) | 0.915 (t 0.85) | 0.934 (t 0.85) |
| **Matching IDF1, fingerprints + travel time, t 0.80** | 0.965 | **0.980** (fixed ids 0.982) |
| Joined pairs right / true pairs found | 35 of 41 / 35 of 40 | 35 of 39 / 35 of 40 |

- The crop mAP was recomputed on the Mac from the downloaded checkpoint: 0.845, the same as in Colab.
- The threshold sweep used the same values as before (0.70–0.90); 0.80 is still the best, so no new choice was made.
- Val mAP is almost flat from epoch 13 (0.837) to 20 (0.845): more epochs of this recipe would add little.
- For reference, pipeline B reports 0.975 on the same gt tracks (TransReID, greedy matcher, threshold 0.70).
- ByteTrack on YOLOv9 (val): 295 tracks → 255 predicted global ids, 40 predicted cross-camera links (1 epoch: 254 / 41).
  Not scored (see section 7 of `docs/bytetrack_integration.md`).
- Outputs: `outputs/reid/osnet_x025_colab_e20_val_gt/`, `outputs/reid/osnet_x025_colab_e20_val_all_bytetrack_on_yolov9c_1280_val/`,
  `outputs/matching/dev_e20_val_*`, `outputs/matching/osnet_e20_time_t080_val_bytetrack_on_yolov9c_1280/`.
  Reports: `reports/metrics/reid_eval_osnet_x025_colab_e20_val.json`, `reports/matching_dev_sweep_val_osnet_x025_colab_e20.csv`.

## 4. Limits

- OSNet x0.25 is a small model. After 20 epochs on Colab its val mAP is flat; a larger gain would need a bigger
  model (x1.0) or stronger augmentation.
- For the gt tracks, the val crops are existing ReID dataset images, not new cuts from the videos. 160 of 165 tracks
  have images; the 5 without images stay alone and are still counted in the score. (The ByteTrack tracks use crops
  cut from the videos, see section 6.)
- The val window is short (90 s), with only 40 true cross-camera pairs and no vehicle seen by 3–4 cameras. One pair
  more or less moves recall by about 2.5 points.
- Matching is greedy (it takes the best pair first) and uses one threshold for all camera pairs.
- It cannot join two pieces of one vehicle on the same camera (a broken track).

## 5. Checks we did

- **Scorer:** compared with brute force and with an independent algorithm (networkx) on hundreds of random cases and
  on the real data. They give the same results. Duplicate rows raise an error, so no box is counted twice.
- **Test window:** every script now refuses the test window unless `--unlock-test` is given.
- **Reproducible:** the checkpoint checksum, settings, input files and exact commands are recorded
  (`src/matching/README.md`, section 0). Re-running gives a byte-identical result.
- **Data issue found:** in the ground-truth file `outputs/matching/gt/global_ids.csv`, id 644 covers two different
  vehicles: a red dump truck and a tan Kia. The ReID split already corrects this, but the data preparation step does
  not. We did not change the file. The scorer reports both versions, 0.965 as is and 0.967 corrected. Data/evaluation:
  please move the fix into prepare.

## 6. Next steps

**To finish step 3:**
1. ✅ `params.yaml` now uses the 20-epoch model (`matching.run: osnet_e20_time_t080_val`, IDF1 0.980 on val). The
   1-epoch run `osnet_e1_time_t080_val` stays as the recorded baseline.
2. Run the test window **once**, after all choices are fixed:
   - ReID mAP on the ReID test split;
   - cross-camera IDF1 on the test window. Crops cut from the videos for the test gt tracks already exist in DVC
     (`data/interim/track_crops`), so no videos are needed.
3. Before that, refit the travel-time ranges with the corrected vehicle ids (affects camera 2→4 and 4→1 only).

**For integration (before the Dec 11 meeting):**

Done on Dec 6 (details: `docs/bytetrack_integration.md`):
- Carina's ByteTrack (on RF-DETR) val tracks were converted to the shared format with a small importer
  (`src/tracking/import_xyxy.py`). The import checks passed: 4 cameras, 320 tracks, no duplicates, no row dropped.
- 2,483 crops were cut from the 4 videos with `src/reid/cut_track_crops.py` (it now takes a window and any tracking
  run) and embedded with the same OSNet. All checks pass.
- The matcher ran unchanged on these tracks: 320 tracks became 273 vehicles (47 links). There is **no score yet**.

Dec 7, YOLOv9 (Abhi): the per-frame val detections arrived and were checked: all 1,350 frames, the same frame
numbering and 4K pixels as our tracks. Carina's ByteTrack, with her settings unchanged, was run on them for the
check, and still needs her confirmation. The resulting 295 tracks went through crops → OSNet → matching unchanged:
254 vehicles, 41 links, not scored yet (`docs/bytetrack_integration.md` §6b).

Still open:
4. **Scoring with predicted boxes:** the scorer must first pair predicted boxes with ground-truth boxes per frame
   (overlap ≥ 50%) and apply the parked-car filter and masks. Not built yet; protocol to agree with data/evaluation.
5. **Broken tracks:** a rule to join two pieces of one vehicle on the same camera (no time overlap, short gap, very
   similar). 40 candidate pairs on ByteTrack val were blocked by the one-track-per-camera rule.
6. **From Carina:** the run in DVC, confirmation of the box and frame conventions, and confidences if available.
7. **Videos:** today they exist only inside `RoundaboutHD.zip`; decide on DVC or the shared drive.
8. **Parked cars and false tracks** from the detector: check how they behave on val.

## 7. What we hand over

- **To OD:** `outputs/matching/<run>/global_ids.csv` with columns `cam,track_id,global_id`, one row per track,
  including unmatched tracks. Rows with the same `global_id` are one vehicle, with at most one track per camera.
  Single-camera vehicles are global ids with a single row; in our output they are **not** marked by ids ≥ 10000 as in
  the ground truth.
- **To the team:** `outputs/reid/<run>/<cam>.npz` (one 512-number fingerprint per track) and the scorer
  `src/evaluation/mtmc_eval.py`. The scorer sits in the data/evaluation folder, so its owner should review it.

## 8. Where to find things

| What | Where |
|---|---|
| This summary | `docs/reid_matching_summary.md` |
| Matching details, baseline record, exact commands | `src/matching/README.md` |
| ReID / track fingerprints details | `src/reid/README.md` |
| OSNet training on the laptop | `docs/osnet_training.md` (Colab: `docs/osnet_colab.md`) |
| Short message to the team | `docs/team_update_matching_2026-12-06.md` |
| ByteTrack tracks → ReID → matching (val) | `docs/bytetrack_integration.md` |
| Scores | `reports/metrics/*.json`, `reports/matching_dev_sweep_val.csv` |
| Code | `src/reid/`, `src/matching/`, `src/evaluation/mtmc_eval.py`, `src/tracking/import_xyxy.py`, tests in `tests/` |

Not in git (too big, or generated): model weights, fingerprints and run folders. They stay local and can be shared
through DVC.
