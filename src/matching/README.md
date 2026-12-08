# Matching stage: first baseline on the val window (Dec 6, 2026, branch `reid/osnet-cross-camera`)

Goal: link per-camera tracks into cross-camera vehicles, `outputs/matching/<run>/global_ids.csv`
(`cam,track_id,global_id`, docs/pipeline_contract.md), scored with cross-camera IDF1.

Inputs used here: gt tracks (`outputs/tracks/gt`), OSNet x0.25 epoch-1 track embeddings
(`outputs/reid/osnet_x025_e1_val_gt`, see `src/reid/README.md`), val window frames 1–1350. No test data, no retraining.
GT vehicle/global ids are never read by the matcher. They are used for: the travel-time prior (train window only),
the score, the threshold choice on val (development), and the error analysis.

## 0. Baseline record (frozen Dec 6, 2026; everything below is reproducible from it)

| Item | Value |
|---|---|
| Code | branch `reid/osnet-cross-camera`, commit `256c823` (files listed in §7) |
| ReID checkpoint | `models/reid/osnet/mac_epoch1_resume_01/best.pt`, sha256 `84c72d8205ab232ff8dbea7179f17b8271b359ab053205c10b9169a5f566c09a` (OSNet x0.25, 1 epoch, input 256×128 w×h, 512-d; `docs/osnet_training.md`) |
| Split / window | `params.yaml` `det_split.windows`: prior fitted on **train 1801–6750**, matching and score on **val 1–1350**; test 7201–9000 untouched (locked) |
| Tracks | gt tracks `outputs/tracks/gt/<cam>.csv` (165 tracks with a row in val), cut at the window edges |
| Crops | **not cut from the videos** (not on this Mac): existing ReID-subset images that sit exactly on a gt box (same cam, frame, track, size within 1 px), `data/interim/track_crops_subset/index.csv` (sha256 `899e3b4f…d6ae73`), `src/reid/subset_track_crops.py`. 160 of 165 tracks covered; per-track crops span a median 63–92% of the track's life (minimum 10%); 5 tracks have no image at all (cam02 57, cam03 73, 86, 93, cam04 62) |
| Crop choice + aggregation | `pick_frames` of `cut_track_crops`: up to K = 8 crops spread evenly over the track, boxes ≥ 47×35 px preferred; embedding per crop (L2-normalised by the model), **track = mean of its crop embeddings, L2-normalised again** (`src/reid/embed_tracks.py:track_means`); CPU, 2 threads, batch 4 |
| Embeddings | `outputs/reid/osnet_x025_e1_val_gt/cam01..04.npz` (38, 34, 45, 43 tracks); sha256 cam01 `56669e96…`, cam02 `323a085f…`, cam03 `a8428e57…`, cam04 `3e5c07db…` |
| Travel-time prior | `models/matching/travel_times_train.json` (sha256 `d63dcb72…3fec19`), windows [q05 − 5 s, q95 + 15 s] per ordered camera pair, gt tracks + **prepare's** gt ids of the train window (see §1.4 for a known gt error in it) |
| Matcher | `src.matching.appearance_time:AppearanceTimeMatcher`, `sim_threshold: 0.8`, `use_time: true`, `report_margin: 0.1` (`params.yaml` `matching`) |
| Threshold choice | **0.80 chosen on the same val window** that is scored (5 values tried: 0.70–0.90) → development result, not an independent one |
| Output | `outputs/matching/osnet_e1_time_t080_val/global_ids.csv` (sha256 `7c94b7ff…ae7a`), `decisions.csv`, `errors.csv`, `errors_fixed_ids.csv`; `reports/metrics/match_osnet_e1_time_t080_val_val.json` |
| gt inputs (data-eval) | `outputs/tracks/gt/*.csv`, `outputs/matching/gt/global_ids.csv` (sha256 `a33c0285…f68b2`), `outputs/reid_split/gt/crops.csv` (`fe882b00…61cc`) |
| Environment | Python 3.12 venv, torch 2.15.0, numpy 2.5.5, pandas 2.3.3; MacBook Pro M1 Pro 16 GB, CPU only |

Result (val, development):

| | IDF1 | link precision | link recall | global ids |
|---|---|---|---|---|
| every track alone (reference) | 0.806 | – | 0.00 | 165 |
| **chosen run, prepare's gt ids** | **0.965** | 0.854 (35/41) | 0.875 (35/40) | 124 |
| chosen run, gt ids with the identity fixes (§1.4) | 0.967 | 0.878 (36/41) | 0.878 (36/41) | 124 |
| gt ids as prediction (upper bound) | 1.000 | 1.00 | 1.00 | 124 |

Exact commands (each takes seconds on CPU; the embedding step about 10 s):
```
.venv/bin/python -m src.reid.subset_track_crops --window val
.venv/bin/python -m src.reid.embed_tracks --model src.reid.osnet:OSNet \
    --weights models/reid/osnet/mac_epoch1_resume_01/best.pt \
    --index data/interim/track_crops_subset/index.csv --run osnet_x025_e1_val --tracks gt \
    --batch 4 --device cpu --threads 2
.venv/bin/python -m src.reid.check_track_embeddings --run osnet_x025_e1_val_gt \
    --index data/interim/track_crops_subset/index.csv --model src.reid.osnet:OSNet \
    --weights models/reid/osnet/mac_epoch1_resume_01/best.pt
.venv/bin/python -m src.matching.travel_times      # prior, train window -> models/matching/travel_times_train.json
.venv/bin/python -m src.matching.run               # params.yaml matching -> outputs/matching/<matching.run>/ + score
                                                    # (1-epoch record: osnet_e1_time_t080_val; now osnet_e20_time_t080_val)
.venv/bin/python -m src.matching.dev_sweep         # development table (val) -> reports/matching_dev_sweep_val.csv
.venv/bin/python -m src.evaluation.mtmc_eval --run osnet_e1_time_t080_val --window val
.venv/bin/python -m unittest tests.test_matching tests.test_embed_tracks
```
Re-running `src.matching.run` gives a byte-identical `global_ids.csv` (checked: identical to the sweep's 0.80 run).

## 1. Time model

### 1.1 Observed on the data (gt tracks)

- **Compared moments:** for two tracks on different cameras, ordered by (first frame, last frame),
  `gap = later.first_frame - earlier.last_frame` (exit of one view → entry of the next).
- **Train window (frames 1801–6750, 161 multi-camera gt ids, `src/matching/travel_times.py`):**
  - no negative gap between neighbouring cameras (no overlapping views); shortest neighbour gap 325 frames (21.7 s,
    2→3, vehicle 666, §1.4);
  - both directions; vehicles often leave the corridor (only 24 of 161 see all 4 cameras);
  - non-neighbour gaps ≈ sum of neighbour gaps (1→3 median 92 s); long right tails (1→2 up to 125 s);
  - no gt id has two tracks on one camera in the train window.
- **Val window (frames 1–1350):** 40 cross-camera gt links (39 multi-camera ids; 643 links cam02 14 to two cam03
  pieces), all between neighbouring cameras, gaps 23.3–60.7 s, **all 40 inside the windows** (41 of 41 with the
  identity fixes). Two gt ids have two tracks on one camera: 643 (cam03 86 + 80, the D07 split) and 644 (cam03 78 +
  526, two different vehicles under one id, §1.4).

### 1.2 Assumptions taken from the contract / dataset, not re-checked here

- 15 fps and the 4 videos synchronised frame by frame (contract); frame numbers 1-based.
- Camera order along the corridor cam01 – cam02 – cam03 – cam04 (contract). Consistent with the gaps above, but the
  matcher does not use the order directly: the windows are learned per ordered camera pair.
- World coordinates are all -1 and there are no entry/exit zones yet: no direction or lane per track.
- The contract's "shortest 8 s (2→1)" is not seen with this exit→entry measure on the train window.

### 1.3 Windows and window edges

Windows = [q05 − 5 s, q95 + 15 s] per ordered pair, fixed, not tuned on val (`models/matching/travel_times_train.json`):

| pair | median | window | | pair | median | window |
|---|---|---|---|---|---|---|
| 1→2 | 29.7 s | 20.2–52.6 s | | 2→1 | 30.2 s | 20.8–54.1 s |
| 2→3 | 48.2 s | 35.5–71.8 s | | 3→2 | 51.1 s | 37.0–75.3 s |
| 3→4 | 41.1 s | 28.4–78.2 s | | 4→3 | 40.5 s | 32.0–71.9 s |
| 1→3 | 91.8 s | 75.2–122.6 s | | 2→4 | 101.5 s | 73.4–149.3 s |

(plus 3→1, 4→2, 1→4, 4→1 with 12–19 train pairs each). By construction about 5% of true gaps fall below q05; the
margin covers part of them (the 21.7-s 2→3 gap of 666 would be rejected).

**Window edges (corrected Dec 6).** The earlier note said a track cut at the window end "can only be the earlier
member of a pair and so stays alone". That is wrong: such a track is often the *later* member of a pair whose
other track lies fully inside the window. What actually happens:
- The val window starts at video frame 1, so no track is cut at the start. **21 of 165 val tracks are cut at
  frame 1350** (they continue after it).
- The gap uses only `later.first` and `earlier.last`. A cut at the end changes only a track's `last`, which is used
  only when that track is the earlier member, and then its partner starts after the window anyway. So the cut never
  changes a gap that can be measured inside the window; the time check is unbiased for cut tracks.
- Of the 21 cut tracks, 10 have a gt partner inside the window: 9 cross-camera links plus cam03 526, whose only
  in-window gt partner is the same-camera piece cam03 78. **7 of the 9 links are found**; the 2 missed (cam01 98 ↔
  cam02 34, cam04 59 ↔ cam03 33) are similarity misses (0.74–0.80), not edge effects. cam03 526 was linked to cam02 28,
  which is correct under the identity fix (§1.4).
- The other 11 cut tracks have their gt partner outside the window or none. 10 stay alone; cam04 58 was linked to
  cam03 36 (a false merge: its true partner is after frame 1350).
- What the cut does change: embeddings use only in-window crops, and window-cut tracks contribute fewer boxes to
  IDF1. On the test window (starts at 7201, mid-video) tracks will also be cut at the start; the same argument holds.
- Train-window prior: pairs whose partner lies outside 1801–6750 are not measured, which slightly favours short gaps.

### 1.4 gt identity error found in the prior (not fixed in the gt files)

`travel_times_train.json` had `cam02->cam04 min = -27` frames (and `cam04->cam01 min = 349`, against q05 = 1,289).
Both come from Multi_CAM id **644**, which prepare writes to `outputs/matching/gt/global_ids.csv` for five tracks:

| track | frames | official ReID file id | what it is (crops) |
|---|---|---|---|
| cam03 78 | 1117–1287 | 0606 | red dump truck |
| cam03 526 | 1288–1486 | 0653 | tan Kia Sorento (D07 piece of track 86) |
| cam02 97 | 2019–2148 | 0606 | red dump truck |
| cam04 81 | 2121–2317 | 0653 | tan Kia Sorento |
| cam01 162 | 2666–2985 | 0606 | red dump truck |

cam02 97 and cam04 81 are on screen at the same time although cam03 lies between them, so one id cannot be right.
The contract already documents this (ReID split, "Identity fixes"; `reports/figures/reid_check_87_644.jpg`):
cam03 526 + cam04 81 are vehicle 87 (the Kia, cam02 track 28), the rest of 644 is the dump truck; and 161 → 78 is one
black Chevrolet Colorado (test window only). These fixes are applied in `src/data/reid_split.py`
(`SAME_VEHICLE`, `TRACK_VEHICLE`) and used by `reid_track_eval`, **but not by prepare**, so `global_ids.csv` still
has the error. Effect here:
- Prior: with the fixes, cam02→cam04 has 23 pairs (min 1,150 frames, window 83.1–149.8 s instead of 73.4–149.3 s)
  and cam04→cam01 11 pairs (window 133.2–184.3 s instead of 80.9–183.9 s). No neighbouring pair changes, so the
  val result (neighbour pairs only) is unaffected. The frozen prior file is kept as it is; **refit it on fixed ids
  before the test run** once data-eval decides where the fixes live (test can hold non-neighbour pairs).
- Score: the "false merge" cam02 28 ↔ cam03 526 is correct under the fixes. `mtmc_eval` reports both views (§3).
- The other outlier, 666 (cam01 → cam02 125 s, cam02 → cam03 21.7 s), looks like one black Chevrolet Silverado on
  the crops of cam01–03 and has one official file id (0675): plausible (a stop, then a fast pass), kept as is.

## 2. Matcher (`src/matching/appearance_time.py:AppearanceTimeMatcher`, shared `Matcher` interface)

1. Each track is its own group; tracks without an embedding stay alone (`no_embedding`).
2. Pairs of tracks on different cameras, score = cosine similarity of the unit embeddings; in time mode a pair must fit
   its camera-pair window (a camera pair without a window = incompatible).
3. Pairs from the highest similarity down, until the threshold. Two groups merge only if the merged group has at most
   one track per camera **and every cross-camera pair inside it** passes the threshold (and the time window).
   This complete-link rule stops chaining: A~B and B~C do not make A=C unless A~C passes too.
4. Deterministic: ties broken by cam/track id; groups numbered 1..N by earliest (first frame, cam, track id).

Limits: greedy, not a global optimum; one threshold for all camera pairs; complete-link can keep apart a true 3–4
camera group whose end cameras look different (not tested by val: its groups have 2 cameras); same-camera fragments
of one vehicle are never joined; no direction or lane information.

Global id numbering: 1..N over all tracks. Unlike gt, a predicted single-camera vehicle is **not** marked by
`global_id ≥ 10000`; a single-camera vehicle is a global id with one row.

`src/matching/run.py` (stage entry, builds the matcher from `params.yaml` `matching`) writes per run:
- `global_ids.csv`: one row per track of the window, **including tracks without an embedding**, each as its own id;
- `decisions.csv`: every pair with similarity ≥ threshold − 0.1: similarity, gap (frames, s), time_ok, decision,
  reason (`merged`, `already_grouped`, `below_threshold`, `time_window`, `camera_conflict`, `group_low_similarity`,
  `group_time_conflict`) and the `no_embedding` tracks;
- `errors.csv`, `errors_fixed_ids.csv` (scorer) and, from the sweep, `errors_explained.csv` (analysis only).

## 3. Score (`src/evaluation/mtmc_eval.py`, new: no shared multi-camera IDF1 scorer existed; to agree with data-eval)

- ID measures (Ristani et al. 2016) over **all boxes of all 4 cameras in the window**: each gt track box carries its
  gt global id; the prediction gives each box its track's predicted global id. Exact one-to-one assignment of gt ids
  to predicted ids over the whole window (Hungarian, own implementation), IDF1 = 2 IDTP / (2 IDTP + IDFP + IDFN).
- Scope: 165 gt tracks with a row in frames 1–1350, 33,844 boxes, 124 gt ids, 40 cross-camera gt links. A gt track
  missing from the prediction counts all its boxes as IDFN. Parked filter and masks change nothing for SCT gt
  (contract) and are not applied. With gt tracks, predicted boxes = gt boxes, so IDP = IDR.
- **GT tracks only.** A predicted track that is not a gt track of the window raises an error. It is **not** a scorer
  for predicted (ByteTrack) boxes yet (§6).
- Input checks: duplicate (cam, track_id) rows in the prediction or the gt ids, duplicate (cam, frame, track_id) gt
  boxes, or a missing predicted global_id raise an error; the box count is checked after every join, so no box is
  counted twice.
- Two label views: `IDF1` etc. with prepare's `global_ids.csv` (main), and `fixed_IDF1` etc. with the identity fixes
  of §1.4 applied in memory (the gt file is not changed).
- Reported next to IDF1, under their own names: cross-camera **link** precision/recall (track pairs on different
  cameras sharing an id). Not IDF1, not ReID Rank-1.
- **Verification** (`tests/test_matching.py`, 21 tests here):
  - assignment = brute force on small matrices, and = networkx `max_weight_matching` (blossom, an independent
    algorithm) on 60 random matrices up to 11×11 with many ties;
  - IDF1 = an independently written brute-force IDF1 (every one-to-one map of gt ids to predicted ids) on 300 random
    cases with unpredicted boxes, and IDTP + IDFN = gt boxes, IDTP + IDFP = predicted boxes;
  - hand-computed cases: false merge 8/12, split 6/8, missing track 4/6, singletons / swap 0.6, window cut;
  - duplicate rows and missing ids raise; the test-window lock; the identity-fix view leaves its input unchanged.
  - On the real val data the Hungarian IDTP (32,651 of 33,844 boxes, 124×124 table) equals networkx's.
- Reference points: gt ids as prediction → 1.000; every track alone → **0.806** (most val vehicles are seen by one
  camera only, so the scale starts high).

**Test lock (all entry points of this work):** `src.matching.run` (inside `run()`, so callers such as
`dev_sweep` are covered), `src.evaluation.mtmc_eval` (CLI and `load_gt`), `src.reid.embed_tracks` (refuses crops in
the test window), `src.evaluation.reid_eval --split test`, `src.reid.osnet_eval --split test`,
`src.reid.cut_track_crops` (default window test): all need `--unlock-test`. `dev_sweep`, `subset_track_crops` and
`src.tracking.import_xyxy` accept val only; `travel_times` reads train only.
Not locked (other owner, unchanged): `src.evaluation.reid_track_eval` (scores whatever embedding run it is given).

## 4. Development results on val (thresholds chosen on val: not an independent evaluation)

`python -m src.matching.dev_sweep`, thresholds fixed in `params.yaml` `matching.dev_thresholds`.
All 165 gt tracks scored; the 160-embedded-tracks-only IDF1 differs by ≤ 0.002.

| mode | thr | IDF1 | fixed IDF1 | link P | link R | links pred / correct | false merges | missed links |
|---|---|---|---|---|---|---|---|---|
| appearance | 0.70 | 0.658 | 0.660 | 0.25 | 0.88 | 139 / 35 | 104 | 5 |
| appearance | 0.75 | 0.737 | 0.738 | 0.32 | 0.83 | 104 / 33 | 71 | 7 |
| appearance | 0.80 | 0.827 | 0.829 | 0.43 | 0.80 | 75 / 32 | 43 | 8 |
| appearance | 0.85 | 0.915 | 0.915 | 0.74 | 0.78 | 42 / 31 | 11 | 9 |
| appearance | 0.90 | 0.900 | 0.900 | 0.85 | 0.55 | 26 / 22 | 4 | 18 |
| appearance + time | 0.70 | 0.942 | 0.943 | 0.72 | 0.95 | 53 / 38 | 15 | 2 |
| appearance + time | 0.75 | 0.948 | 0.950 | 0.75 | 0.93 | 49 / 37 | 12 | 3 |
| **appearance + time** | **0.80** | **0.965** | **0.967** | 0.85 | 0.88 | 41 / 35 | 6 | 5 |
| appearance + time | 0.85 | 0.962 | 0.962 | 0.97 | 0.78 | 32 / 31 | 1 | 9 |
| appearance + time | 0.90 | 0.920 | 0.920 | 0.96 | 0.55 | 23 / 22 | 1 | 18 |

(link P/R, false merges and missed links with prepare's gt ids.)
- The time window is what makes matching work: appearance alone at its best (0.85) gives 0.915; adding time gives 0.965.
- Chosen (development): appearance + time, threshold 0.80. 0.85 is within 0.003; with 40 links one link ≈ 2.5 recall
  points, so 0.80 vs 0.85 is not a reliable difference. The fixed-id view does not change the ranking.

Errors of the chosen run (`errors_explained.csv`, prepare's gt ids):
- 6 false merges, similarity 0.81–0.90, all inside the time window. Of these, cam02 28 ↔ cam03 526 is correct under
  the identity fix (so 5 real false merges); cam02 34 ↔ cam03 1 (0.90) took the place of cam02 34's true partner
  cam01 98 (0.80); cam04 58 is cut at frame 1350 and its true partner lies after it; the other three involve
  single-camera gt vehicles (cam01 13 ↔ cam02 44 and cam02 15 ↔ cam03 56: one side; cam02 36 ↔ cam03 14: both sides).
- 5 missed links: 4 true pairs with similarity 0.74–0.80 (below threshold, time fine); 1 (cam02 14 ↔ cam03 86) because
  cam03 86 is a 6-frame piece without an embedding.
- Same-camera fragments in val gt (643: cam03 86 + 80) cannot be joined by this matcher.

## 5. Run it

See §0. All runs take seconds on CPU (sweep of 10 settings: 3 s, peak 380 MiB; scorer: 0.5 s, 140 MiB).

## 6. From gt tracks to ByteTrack (next; partly done)

Update Dec 6: Carina's ByteTrack val tracks are imported in the contract format and a 3-track check
(video crops → OSNet embeddings) passes. The full val run followed: all 320 ByteTrack tracks cut, embedded and
matched with this matcher and the same settings (`outputs/matching/osnet_e1_time_t080_val_bytetrack_on_rfdetr_medium_1280/`:
320 tracks → 273 global ids, 47 links). It is **not scored**; see `docs/bytetrack_integration.md` §5. Still open:
predicted-box scoring, broken tracks, parked/false tracks. Dec 7: the same for ByteTrack on YOLOv9 every-frame
detections (`outputs/matching/osnet_e1_time_t080_val_bytetrack_on_yolov9c_1280/`: 295 tracks → 254 global ids,
41 links; not scored), see `docs/bytetrack_integration.md` §6b.

ByteTrack exists on branch `bytetrack` (Carina, Dec 5: tuned on val, MATCH 0.9, LOST 2 s; IDF1 0.814 val / 0.836 test
on RF-DETR Medium 1280 boxes). That branch is a separate code base (no common history with `main`): it writes
`runs/bytetrack_on_rfdetr_medium_1280/<split>/<cam>.csv` with `frame,track_id,x1,y1,x2,y2` (no score, no cls), and
the run is not in DVC (only `runs/botsort_on_rfdetr_medium_1280.dvc` is). To use it without a second pipeline:
- **Tracks:** ByteTrack val (later test) tracks in the contract format `outputs/tracks/bytetrack/<cam>.csv`
  (`frame,track_id,x,y,w,h,score,cls`, 1-based frames, 4K pixels, frames 1–1350 for val), via `src/common/io.py`,
  plus DVC. Then `params.yaml` `matching.input: bytetrack`; no matcher change.
- **Crops / embeddings:** ReID-subset images exist only for gt boxes, so ByteTrack crops must be cut from the 4K
  videos: `src/reid/cut_track_crops.py` (now test window only and the BoT-SORT path; needs a window option and a
  `bytetrack` entry in `TRACKS`) and the videos at `data/raw/RoundaboutHD` (about 6 s per camera and window). Then
  `embed_tracks --tracks bytetrack` gives `outputs/reid/osnet_x025_e1_val_bytetrack/`.
- **Scoring predicted boxes:** `mtmc_eval` must first assign predicted boxes to gt boxes per frame (IoU ≥ 0.5,
  one-to-one), count unmatched predicted boxes as IDFP and unmatched gt boxes as IDFN, and apply the parked filter
  and masks to both sides (contract). Not implemented; `assign_gt_ids` (per-track labels) is not enough for IDF1.
- **Fragmented tracks:** a vehicle in several tracks on one camera. The one-track-per-camera rule leaves all but one
  piece alone. Needs a same-camera joining rule (no time overlap, short gap, high similarity) or a group that allows
  several non-overlapping tracks per camera; check on val.
- **Parked cars and false tracks:** ByteTrack on detector boxes keeps parked cars; they have no partner in time and
  mostly stay alone, but long tracks distort the time check; check on val.
- **Final numbers:** fix every choice on val (including the prior refit of §1.4), then run once on the test window
  with `--unlock-test`.

## 7. Files of this stage (all uncommitted)

`src/matching/{appearance_time,travel_times,run,dev_sweep}.py`, this README, `src/evaluation/mtmc_eval.py`,
`tests/test_matching.py`, `params.yaml` (`matching` section), `models/matching/travel_times_train.json`
(git-ignored, `/models/**`), `reports/matching_dev_sweep_val.csv`, `reports/metrics/match_*_val.json`.
Run folders `outputs/matching/dev_val_*` and `outputs/matching/osnet_*` are generated and git-ignored
(`outputs/matching/.gitignore`); share them through DVC if needed.
