# Matching: one matcher for both pipelines (Dec 8, 2026)

Branch `matching/one-matcher` (on top of `manual_matching`). This page sums up why and how the two pipelines were
compared with one matcher, what came out, and how to run it again. Section 3.3 (stitched tracks, Dec 16-17) is on
branch `hailo-stitched`.

## 1. Why

The team has two complete pipelines:

| | Pipeline A (Udhay, Simon) | Pipeline B (Mila) |
|---|---|---|
| Detection | RF-DETR Medium 1280 | YOLOv9c 1280 (Abhijith) |
| Tracking | BoT-SORT | ByteTrack (Carina) |
| ReID | TransReID (ViT-B/16 + SIE + JPM, 256 x 256, `transreid_256`) | OSNet x0.25 (256 x 128, 20 epochs on Colab) |
| Matching | `greedy.py`: neighbouring cameras, 20-65 s, threshold 0.70, chains allowed | `AppearanceTimeMatcher`: all camera pairs, a learned window per pair, threshold 0.80, no chains |
| Scorer | `matching/evaluate.py` | `src/evaluation/mtmc_eval.py` (perfect tracks only) |

Their matching scores (val, perfect tracks: A 0.975, B 0.982) couldn't be compared: the ReID model, time windows,
camera pairs, merge rule, threshold, crops per track and scorer all differed at once. Goal: **one matcher and one
scorer for both pipelines**, with only the threshold per ReID model (each model's similarities have their own scale).

## 2. The plan (as carried out)

| Step | What | Result |
|---|---|---|
| 0 | Worktree of `manual_matching`, `dvc pull` of what matching needs, rerun Udhay's matcher | Same rows and IDF1 as Udhay (val 0.9748, test 0.9673) |
| 1 | Do Udhay's gt ids have the identity fixes (ids 644 and 161)? | Yes: `dataset/cross_camera/global_ids.csv` = prepare's file + the 4 fixed tracks. No second scorer view needed |
| 2a | `travel_times.py`: allowed time per ordered camera pair, **train split only** | Same windows as Mila's. Udhay's 20-65 s keeps 98.8% of train trips between neighbours |
| 2b | `matchers/greedy.py`: switches `PAIRS`, `WINDOWS`, `CHAINS` in `settings.py`; one threshold per ReID run | Udhay's defaults reproduce his results exactly |
| 3 | `reid/models/osnet.py`: Mila's model in this structure; OSNet fingerprints of the same tracks, cut from the video | Same embeddings as her adapter (difference < 4e-7); same tracks in the same order as TransReID |
| 4 | `analysis/matching/choose_variant.py`: choose ONE variant for both models on val (perfect tracks), threshold per model | see 3.1 |
| 5 | `analysis/matching/compare.py`: every tracker x ReID model, the same matcher, val | see 3.2 |
| 6 | The same on test, once all choices were fixed | see 3.2; test was run twice (bug, see 4) |

Rules that stayed fixed throughout:
- Settings are chosen on **val**, with the **perfect tracks** (only ReID and matching differ there). Nothing is tuned on
  tracker tracks or on test.
- Decision rule for the variant, written down before the sweep: per model and variant the best threshold
  (0.30-0.95, steps of 0.05); the highest **average** IDF1 of both models wins; a simpler variant within 0.005 wins.
- Both models get the **same 10 crops per track**, cut from the videos (`reid/fingerprint_tracks.py`).
- Score: `matching/evaluate.py`, IDF1 over all 4 cameras. Main view "on the road": parked cars and other traffic are
  left out, as they are neither right nor wrong. Also shown: "all boxes".

## 3. Results

### 3.1 The matcher (val, perfect tracks, after the fix in section 4)

| Variant | TransReID | OSNet x0.25 | Average |
|---|---|---|---|
| neighbours + fixed + chains (Udhay's original) | 0.9748 @0.70 | 0.9386 @0.85 | 0.9567 |
| neighbours + fixed + no chains | 0.9748 @0.70 | 0.9438 @0.85 | 0.9593 |
| neighbours + learned + chains | 0.9822 @0.70 | 0.9557 @0.80 | 0.9690 |
| neighbours + learned + no chains | 0.9822 @0.70 | 0.9557 @0.80 | 0.9690 |
| all + learned + chains | 0.9822 @0.70 | 0.9557 @0.80 | 0.9690 |
| **all + learned + no chains** (Mila's idea) ← chosen | **0.9822 @0.70** | **0.9747 @0.80** | **0.9785** |
| *appearance only, no time check* (not a candidate) | 0.9476 @0.75 | 0.9247 @0.85 | 0.9362 |

- **The time check matters most:** without it, IDF1 is 0.03-0.05 lower.
- Learned windows help: cam01-cam02 trips take about 30 s, cam02-cam03 about 50 s, so one 20-65 s window fits badly.
- Chosen: **all + learned + no chains, thresholds TransReID 0.70, OSNet 0.80** (`settings.py` defaults).
- Check: this rule on Mila's own val embeddings gives 0.9823 (she reports 0.982), so port and scorers agree.

### 3.2 The pipelines (IDF1 "on the road"; same matcher for every row)

**Test (frames 7201-9000, 151 vehicles):**

| Tracks | TransReID | OSNet x0.25 | No matching |
|---|---|---|---|
| BoT-SORT on RF-DETR | **0.783** (pipeline A) | 0.762 | 0.608 |
| ByteTrack on YOLOv9 | 0.803 | **0.781** (pipeline B) | 0.627 |
| perfect tracks | 0.952 | 0.955 | 0.718 |

**Val (frames 1-1350, 124 vehicles):**

| Tracks | TransReID | OSNet x0.25 | No matching |
|---|---|---|---|
| BoT-SORT on RF-DETR | **0.772** (pipeline A) | 0.776 | 0.660 |
| ByteTrack on YOLOv9 | 0.808 | **0.789** (pipeline B) | 0.672 |
| perfect tracks | 0.982 | 0.975 | 0.806 |

Vehicles found on test (151 true): BoT-SORT 306 / 310, ByteTrack 265 / 270, perfect tracks 161 / 158
(TransReID / OSNet). "All boxes" IDF1 is 0.45-0.47 on tracker tracks, because that view counts parked cars and other
traffic as wrong. All numbers: `work/matching_comparison_{val,test}.csv`.

What they say:
- **On test the two pipelines are tied (A 0.783, B 0.781).** The cross rows show why: A has the better ReID model
  (about +0.02 on the same tracks), B has the better detector + tracker (about +0.02 with the same model).
- **Best combination: ByteTrack on YOLOv9 + TransReID** (test 0.803, val 0.808). Neither pipeline uses it.
- **With perfect tracks the two ReID models are equal** (0.952 vs 0.955). TransReID's lead shows on tracker tracks,
  whose broken tracks and short pieces are harder.
- **Detection + tracking cost the most:** 0.95 with perfect tracks, 0.78-0.80 with real tracks. The trackers turn
  151 vehicles into 346-395 tracks. Track stitching targets exactly that: see 3.3.
- OSNet x0.25 has about 0.2M parameters against TransReID's about 86M and fits the Hailo-8L. It stays within
  0.02 of TransReID.

### 3.3 Stitched tracks (pipeline B)

Pipeline B is the one that fits the Hailo-8L (YOLOv9 → ByteTrack → OSNet x0.25 → greedy matcher), so broken tracks
were tackled there first: `tracking/stitch.py` (Lukas) joins track pieces split by a short occlusion, e.g. a car
behind the monument on cam01. Matcher, threshold (OSNet 0.80) and fingerprints (10 video crops per track) unchanged.

**Edge rule (new in `stitch.py`):** Lukas's rule alone made ByteTrack's tracks *worse* (tracking IDF1 on val
0.826 → 0.821). Checked against the answer key, 23 of its 58 val links joined two different cars, mostly at the
picture border: one car drives out, another drives in at the same spot within 2 s. Now a piece that ends or starts
within 10 px of the border is never linked (it left or entered the picture, it was not hidden). Val links: 34 same
car / 6 different cars (before: 35 / 23). Tracking IDF1 on val: **0.887**. MAX_GAP and MAX_DIST_W unchanged.
The rule was chosen on val; test was run once afterwards.

**Cross-camera IDF1 "on the road" (OSNet x0.25):**

| | Tracks | No matching | Matched | Gain from matching |
|---|---|---|---|---|
| **Test**, ByteTrack (pipeline B) | 346 | 0.627 | 0.781 | +0.154 |
| **Test**, ByteTrack stitched | 292 | 0.664 | **0.822** | +0.158 |
| Test, perfect tracks | 239 | 0.718 | 0.955 | +0.237 |
| **Val**, ByteTrack (pipeline B) | 295 | 0.672 | 0.789 | +0.117 |
| **Val**, ByteTrack stitched | 231 | 0.722 | **0.850** | +0.128 |
| Val, perfect tracks | 165 | 0.806 | 0.975 | +0.169 |

- **Stitching lifts pipeline B by +0.041 on test (0.781 → 0.822)**, +0.061 on val. It is now above every
  unstitched row in 3.2, including ByteTrack + TransReID (0.803), with the small model only.
- Two parts: stitching alone raises the floor (test +0.037), and longer tracks are a little easier to match
  (gain from matching +0.158 instead of +0.154).
- The gap to perfect tracks shrinks from 0.173 to 0.132 on test. Left: 292 tracks for 239 true ones, and 224
  vehicles found for 151.
- The original stitched run scored 0.8223 on test. We used it as the baseline for tuning below.
- Tried on val only, not used: stitching only cam01 + cam03 (tracking IDF1 0.895). A choice per camera would not
  carry over to other cameras, so every camera is stitched with the same rule.
- `EDGE = None` in `stitch.py` turns the edge rule off (Lukas's original rule).

**Is the OSNet threshold still right for these tracks? (val)** 0.80 was chosen on perfect tracks.
`analysis/matching/choose_threshold.py` (now scored "on the road") on the stitched tracks: **0.80 is still the best**.

**How much would better ReID gain here?** TransReID (about 86M parameters, too large for the Hailo-8L) on the
same stitched tracks, same 10 crops, same matcher, its own threshold 0.70, as a reference for what a stronger ReID
model could reach:

| IDF1 on the road | OSNet x0.25 | TransReID | Difference |
|---|---|---|---|
| Val, ByteTrack | 0.789 | 0.808 | +0.019 |
| Val, ByteTrack stitched | 0.850 | **0.869** | +0.019 |
| Val, perfect tracks | 0.975 | 0.982 | +0.007 |
| Test, ByteTrack | 0.781 | 0.803 | +0.022 |
| Test, ByteTrack stitched | 0.822 | **0.835** | +0.013 |
| Test, perfect tracks | 0.955 | 0.952 | -0.002 |

- A better OSNet could gain **about +0.01 to +0.02 at most** on stitched tracks (val +0.019, test +0.013).
  On test the gap got smaller with stitching (0.022 → 0.013): longer tracks help the small model more.
- Val: both models find 197 vehicles; TransReID does not join more tracks, it joins more of the right ones
  (test: 228 vs 224 vehicles).
- Most of what is left is not ReID: even with TransReID, stitched val is 0.869 against 0.982 on perfect tracks. Most
  of that gap is the tracks themselves (no matching: 0.722 against 0.806: missed and false boxes, remaining breaks).
- After stitching, only 10 breaks inside one true car remain per split (val and test); 7 of 10 (val) and 9 of 10 (test)
  are pieces that overlap in time (the tracker gives a new ID while the old one is still alive), which stitching by
  gap cannot join. MAX_GAP / MAX_DIST_W block only 1-2.
- TransReID on stitched tracks is a reference, not a pipeline (too large for the Hailo-8L). Its test run came after
  the decisions above and changes none of them.

#### Configuration D compared with the previous stitched pipeline (Dec 23)

**Test matching IDF1 rose from 0.8223 to 0.8275 (+0.52 percentage points).**
We scored 972 combinations on validation and ran five through matching. We chose D before
testing because its vehicle count was closest to ground truth (142 vs 124). A scored higher
on validation IDF1 (0.8868 vs 0.8801) but estimated 184 vehicles. Only D ran on test, once.

Old → new compares the saved stitched ByteTrack baseline with D. Both use YOLOv9c detections,
OSNet x0.25 (20 epochs) and greedy matching at 0.80 across all camera pairs with learned
travel windows and no chains. Both tables use the on-road evaluation excluding other cars.

##### Tracking after stitching

| Metric | Validation, old → D | Test, old → D |
|---|---:|---:|
| IDF1 | 0.8867 → 0.9053 (+1.86 pp) | 0.8916 → 0.8998 (+0.82 pp) |
| ID precision | 0.8772 → 0.9012 | 0.8859 → 0.8992 |
| ID recall | 0.8964 → 0.9095 | 0.8974 → 0.9004 |
| MOTA | 0.8471 → 0.8524 | 0.8740 → 0.8811 |
| ID switches | 30 → 17 | 37 → 33 |
| Tracker IDs | 187 → 181 | 246 → 245 |
| False positives | 2,944 → 2,645 | 3,217 → 2,782 |
| Missed boxes | 2,202 → 2,332 | 2,614 → 2,720 |

D reduced false positives and ID switches on both splits, but missed more boxes.

##### Cross-camera matching

| Metric | Validation, old → D | Test, old → D |
|---|---:|---:|
| End-to-end IDF1 | 0.8503 → 0.8801 (+2.98 pp) | 0.8223 → 0.8275 (+0.52 pp) |
| Estimated vehicles | 153 → 142 | 178 → 175 |
| Excess over ground truth | +29 → +18 | +27 → +24 |

The 224 baseline test vehicles mentioned above include all boxes. The on-road filter leaves 178.
Ground truth contains 124 validation vehicles and 151 test vehicles. These counts measure
distinct identities after matching. Trip counting remains a separate task.

##### Reproducing D

Use `HIGH=0.6`, `NEW_TRACK=0.7`, `MATCH=0.9`, `LOST_SECONDS=3`, `SHOW_NEW=False`.
Stitch with `MAX_GAP=30`, `MAX_DIST_W=4.0`, `EDGE=5` and `VEL_ROWS=5`.
The baseline run is `bytetrack_on_yolov9c_1280_stitched`. D uses the same name with
`_D` appended for tracks, OSNet fingerprints and matching outputs. Defaults are unchanged.

## 4. Caveats

1. **Test was run twice.** The first run exposed a bug: with "neighbours" and no chains, the no-chains check also
   required a time window for cam01-cam03 (none exists), so no vehicle seen by 3-4 cameras could form. Val has none
   (val: 84 vehicles on 1 camera, 40 on 2), test has 12. Fix: every pair must be similar enough; time is checked only
   for camera pairs the matcher compares (`check_greedy.py` covers this case). Then the variant was chosen again
   **on val with the same rule** and test run once more. The first test table:
   `work/matching_comparison_test_bug.csv` (same ranking, all values lower).
2. **Udhay's original matcher (with chains) is higher on perfect test tracks:** 0.967 vs 0.952. The no-chains rule
   forms only 4-6 of the 12 three-camera vehicles (Udhay's: 10). Val has no such vehicle, so the val choice couldn't
   see it. All rows use the same matcher, so the comparison stays fair, but absolute values may be a bit low.
3. Thresholds were chosen on perfect tracks and not re-tuned for tracker tracks (the same for both pipelines).
   Checked for OSNet on the stitched ByteTrack tracks (val, on the road): 0.80 is still the best (3.3).
4. Val is small: 41 true links, so one link is worth about 2.5 points of link recall. Differences below about 0.01 IDF1
   are within chance.
5. Likely gt error left in both id files (test window): cam01 track 510 has id 641, but starts 8.2 s after cam02 track
   383 (641) ends; a cam02 -> cam01 trip takes at least about 20 s. To report to data-eval. Affects every row alike.
6. The ByteTrack tracks are Carina's tracker with her settings on Abhijith's YOLOv9 every-frame detections, run by
   Mila; 2.4% of their boxes reach past the image edge (BoT-SORT 1.5%), and crops are cut to the image.

## 5. Run it again

Setup: `pip install dvc pandas numpy scipy opencv-python truststore torch torchvision timm pillow`, then
`dvc pull` (dataset parts, `runs/transreid_256`, `runs/botsort_on_rfdetr_medium_1280`) and the 4 videos as
`videos/cam0X.mp4` (sizes in the main README). OSNet: Mila's checkpoint as `runs/osnet_x025_e20/model.pth`
(sha256 `db9b9617…60eb`). ByteTrack tracks: `runs/bytetrack_on_yolov9c_1280/{val,test}/cam0X.csv`.

```
python matching/travel_times.py                     # windows per camera pair, train split -> matching/travel_times_train.json
python matching/check_greedy.py                     # matcher on made-up cases
python matching/check_evaluate.py                   # scorer on known answers

# track fingerprints (10 video crops per track); TransReID's for labels and BoT-SORT come with runs/transreid_256
REID_RUN=osnet_x025_e20 python reid/fingerprint_tracks.py labels val test
REID_RUN=osnet_x025_e20 python reid/fingerprint_tracks.py botsort_on_rfdetr_medium_1280 val test
REID_RUN=osnet_x025_e20 python reid/fingerprint_tracks.py bytetrack_on_yolov9c_1280 val test
python reid/fingerprint_tracks.py bytetrack_on_yolov9c_1280 val test             # TransReID (CPU on a Mac: ~20 min)

# stitched ByteTrack tracks (section 3.3): in tracking/settings.py set TRACKER = "bytetrack", BOXES = "yolov9c_1280"
# (never run track.py like that: it would overwrite the ByteTrack run), stitch, then set them back
python tracking/stitch.py val test                  # -> runs/bytetrack_on_yolov9c_1280_stitched/
REID_RUN=osnet_x025_e20 python reid/fingerprint_tracks.py bytetrack_on_yolov9c_1280_stitched val test
python reid/fingerprint_tracks.py bytetrack_on_yolov9c_1280_stitched val test     # TransReID reference
TRACKS=bytetrack_on_yolov9c_1280_stitched REID_RUN=osnet_x025_e20 python analysis/matching/choose_threshold.py

python analysis/matching/choose_variant.py          # the sweep on val -> work/matching_sweep_val.csv (~8 min)
python analysis/matching/compare.py val             # all rows -> work/matching_comparison_val.csv
python analysis/matching/compare.py test            # the same on test

# one run on its own, e.g. pipeline B on val:
TRACKS=bytetrack_on_yolov9c_1280 REID_RUN=osnet_x025_e20 python matching/match.py val
TRACKS=bytetrack_on_yolov9c_1280 REID_RUN=osnet_x025_e20 python matching/evaluate.py val
```

Udhay's original matcher: in `settings.py` set `PAIRS = "neighbours"`, `WINDOWS = "fixed"`, `CHAINS = True`. With
TransReID it writes to `runs/greedy_on_labels` as before. Every other setting writes to
`runs/greedy_<reid>_<variant>_on_<tracks>/`.

## 6. Files

| File | What |
|---|---|
| `matching/matchers/greedy.py` | the matcher with its switches (defaults: Udhay's original until Dec 8, now the chosen variant) |
| `matching/settings.py` | switches, thresholds per ReID run, `TRACKS` / `REID_RUN` from the environment |
| `matching/travel_times.py`, `travel_times_train.json` | learned windows (train split) |
| `matching/check_greedy.py` | checks of the matcher |
| `analysis/matching/choose_variant.py` | variant and threshold choice on val |
| `analysis/matching/choose_threshold.py` | IDF1 on the road for every threshold, one tracks + ReID run (val) |
| `analysis/matching/compare.py` | the pipeline table (with the stitched ByteTrack row) |
| `tracking/stitch.py` | track stitching (Lukas), with the edge rule (section 3.3) |
| `reid/models/osnet.py`, `third_party/deep_person_reid/` | OSNet in the `reid/models` structure (torchreid code, MIT) |
| `reid/settings.py` | `REID_RUN` picks the ReID run |

## 7. Open

- DVC: everything in section 3.3 is pushed (DagsHub), including the TransReID fingerprints of the stitched tracks
  (`runs/transreid_256/tracks/bytetrack_on_yolov9c_1280_stitched/{val,test}.npz`).
- Next for pipeline B (to decide): train OSNet with the full recipe (up to about +0.01 to +0.02, see 3.3).
- Optional sensitivity table: all rows with Udhay's original matcher (a further look at test, to be labelled so).
- Tell the team: Mila (her matcher idea chosen; her tracks and model are in), Udhay (`greedy.py`, `settings.py`
  changed, original one setting away), data-eval (cam01 track 510), Lukas (edge rule in `stitch.py`, also changes
  his BoT-SORT run when stitched again; `EDGE = None` turns it off).
- If another ReID model joins later, it needs its own val threshold (`choose_variant.py`) before one test run.
