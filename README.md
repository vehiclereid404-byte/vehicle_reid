# vehicle_reid: manual detection, tracking, ReID and matching

Following vehicles on the RoundaboutHD dataset: 4 roundabout cameras, 3840×2160, 15 fps, 10 minutes each.
Built stage by stage, each one first as a simple working baseline. Detection, tracking, ReID and matching across
cameras are done; trip counting comes next. The progress report (`reports/project_progress_2026-12-07.pdf`, kept
locally) explains every step.

## Setup

```
python -m venv .venv
.venv\Scripts\activate            (Linux: source .venv/bin/activate)
pip install -r requirements.txt
dvc pull                          (gets dataset/ and the runs in runs/)
```

Only `detection/predict_video.py` needs the camera videos. Copy them from the shared drive into `videos/`, renamed:

| File | Shared drive | Size (bytes) |
|---|---|---|
| `videos/cam01.mp4` | [cam01](https://hoktirol-my.sharepoint.com/:v:/g/personal/u_chandran_hok_ac_at/IQCq5ZQHPb2OQpyiC_RqLHmmAb3ro3m1KyWJdRHxYwwoq80?nav=eyJyZWZlcnJhbEluZm8iOnsicmVmZXJyYWxBcHAiOiJPbmVEcml2ZUZvckJ1c2luZXNzIiwicmVmZXJyYWxBcHBQbGF0Zm9ybSI6IldlYiIsInJlZmVycmFsTW9kZSI6InZpZXciLCJyZWZlcnJhbFZpZXciOiJNeUZpbGVzTGlua0NvcHkifX0&e=PnW0tE) | 2,258,398,838 |
| `videos/cam02.mp4` | [cam02](https://hoktirol-my.sharepoint.com/:v:/g/personal/u_chandran_hok_ac_at/IQA0kRLwzsnoRaZFz0V-tnxyAb4eb-lT5BYvyv8aTDB3kQ4?nav=eyJyZWZlcnJhbEluZm8iOnsicmVmZXJyYWxBcHAiOiJPbmVEcml2ZUZvckJ1c2luZXNzIiwicmVmZXJyYWxBcHBQbGF0Zm9ybSI6IldlYiIsInJlZmVycmFsTW9kZSI6InZpZXciLCJyZWZlcnJhbFZpZXciOiJNeUZpbGVzTGlua0NvcHkifX0&e=OGcGW9) | 1,248,996,690 |
| `videos/cam03.mp4` | [cam03](https://hoktirol-my.sharepoint.com/:v:/g/personal/u_chandran_hok_ac_at/IQDqB-UTIOlQQpgWaHeaxENTAbVegkZAG3F_nNQJ6wkj51k?nav=eyJyZWZlcnJhbEluZm8iOnsicmVmZXJyYWxBcHAiOiJPbmVEcml2ZUZvckJ1c2luZXNzIiwicmVmZXJyYWxBcHBQbGF0Zm9ybSI6IldlYiIsInJlZmVycmFsTW9kZSI6InZpZXciLCJyZWZlcnJhbFZpZXciOiJNeUZpbGVzTGlua0NvcHkifX0&e=oFHgKC) | 1,945,000,914 |
| `videos/cam04.mp4` | [cam04](https://hoktirol-my.sharepoint.com/:v:/g/personal/u_chandran_hok_ac_at/IQA31aYl7mYOQLWJfropLVrbAYn7uMNp7IWX4H8Q4VAhi34?nav=eyJyZWZlcnJhbEluZm8iOnsicmVmZXJyYWxBcHAiOiJPbmVEcml2ZUZvckJ1c2luZXNzIiwicmVmZXJyYWxBcHBQbGF0Zm9ybSI6IldlYiIsInJlZmVycmFsTW9kZSI6InZpZXciLCJyZWZlcnJhbFZpZXciOiJNeUZpbGVzTGlua0NvcHkifX0&e=R0ZM6F) | 1,435,846,191 |

Check the sizes after copying: they are all different, so they also tell which video is which camera.

## Folders

```
dataset/                the cleaned, split data (DVC); details in dataset/README.md
analysis/               looking at the data and the results, one folder per stage
  detection/
    look_at_data.py         draws the labels on one frame per camera -> work/look_at_data/
    box_sizes.py            how small the cars get when the picture is shrunk
    mistakes.py             which cars the detector misses, and its false alarms -> work/mistakes/
    choose_confidence.py    precision, recall and F1 at every confidence cut-off
  tracking/
    look_at_tracks.py       how long cars stay in view, gaps, how much they move per frame
    track_breaks.py         where the tracker gives a car a new ID, and why -> work/track_breaks/
  reid/
    look_at_data.py         photos per car, cameras per car, photo sizes -> work/look_at_reid/
  matching/
    look_at_data.py         routes between the cameras, and travel times
    choose_threshold.py     the matcher's score at every similarity threshold (val)
detection/              the detector
  settings.py             paths, and which detector to use
  prepare_data.py         1. training data: pictures at half size, one class "vehicle" -> work/data/
  train.py                2. trains the detector -> runs/<run>/
  predict.py              3. boxes on the pictures of a split -> runs/<run>/predictions/
  evaluate.py             4. grades them: mAP@0.5, precision, recall
  predict_video.py        5. boxes on every frame of the videos, for the tracker -> runs/<run>/every_frame/
  log_to_mlflow.py        sends a finished run to MLflow: settings, every epoch, grades
  check_evaluate.py       checks evaluate.py with fake boxes
  make_transfer.py        packs code + training data for another computer -> transfer.zip
  detectors/              one file per detector: rfdetr.py
tracking/               the tracker (follows each car within one camera)
  settings.py             which tracker, which boxes to track
  track.py                runs the tracker on every frame -> runs/<run>/<split>/<cam>.csv
  evaluate.py             grades the tracks: IDF1, MOTA, ID switches
  stitch.py               joins the pieces of a car that was hidden for a moment -> runs/<run>_stitched/
  trackers/               one file per tracker: botsort.py
reid/                   ReID: a fingerprint per vehicle photo, to recognise a vehicle on another camera
  settings.py             which model, which run
  train.py                trains the model -> runs/<run>/model.pth, metrics.csv
  predict.py              fingerprints of the val/test photos -> runs/<run>/fingerprints/
  evaluate.py             grades them: mAP, Rank-1
  log_to_mlflow.py        sends a finished run to MLflow
  check_evaluate.py       checks evaluate.py with fake fingerprints
  fingerprint_tracks.py   one fingerprint per track, for matching -> runs/<run>/tracks/<tracks>/
  models/                 one file per ReID model: transreid.py
matching/               joins the tracks of the 4 cameras into vehicles
  settings.py             which tracks, which ReID run, which matcher
  match.py                one vehicle ID per track -> runs/<run>/<split>.csv
  evaluate.py             grades it: IDF1 over all cameras
  check_evaluate.py       checks evaluate.py with perfect, no and wrong matching
  matchers/               one file per matcher: greedy.py
runs/                   trained models and results, one folder per run (DVC)
  rfdetr_medium_1280/                         the detector: model, predictions, boxes on every frame
  botsort_on_rfdetr_medium_1280/              the tracker's output on the detector's boxes
  transreid_imagenet/                         ReID before training (ImageNet weights only): fingerprints
  transreid_256/                              the trained ReID model, its metrics, fingerprints of photos and tracks
  greedy_on_labels/                           matching of the perfect tracks
  greedy_on_botsort_on_rfdetr_medium_1280/    matching of our own tracks
videos/                 the camera videos, copied from the shared drive (not saved)
work/                   files the code makes (not saved)
```

## Run

**Detection**
```
python detection/prepare_data.py
python detection/train.py                     (needs a GPU)
python detection/predict.py val train test
python detection/evaluate.py
python detection/predict_video.py val test    (needs a GPU and the videos)
```

**Tracking** (on the boxes from `predict_video.py`; no GPU needed)
```
python tracking/track.py val test
python tracking/evaluate.py val test
python tracking/stitch.py val test
python tracking/evaluate.py val test --stitched
```

**ReID** (on the photos in `dataset/reid/`)
```
python reid/train.py                  (needs a GPU; about 3 hours)
python reid/predict.py val test       (minutes on a GPU, hours on a laptop)
python reid/evaluate.py val test
```

**Matching** (on the tracks in `TRACKS` of `matching/settings.py`; needs the videos, no GPU)
```
python reid/fingerprint_tracks.py labels val test                            (15–45 minutes per split on a laptop)
python reid/fingerprint_tracks.py botsort_on_rfdetr_medium_1280 val test
python matching/match.py val test
python matching/evaluate.py val test
```

Settings are chosen on val; test is scored once per model, at the end.

**On the GPU computer:**
1. Copy the code there: drag the stage's folder (`detection/` or `reid/`) over the VS Code tunnel. Detection's
   training data: run `python detection/make_transfer.py` and copy `transfer.zip`. ReID's: copy `dataset/reid/`.
2. Start long jobs so they keep running when the connection drops, and log every line straight away:
   `nohup python -u detection/train.py > train.log 2>&1 &`
3. Copy the run folder `runs/<run>/` back here, without the big restart files (`*.ckpt`, `last.pth`).

## Change the detector

Every file in `detection/detectors/` has the same three functions:

```
train(data_dir, run_dir)    train, and save everything in run_dir
load(run_dir)               load the trained model
predict(model, image)       boxes in one picture: (x1, y1, x2, y2, score) in its pixels
```

To try another detector (for example YOLO):
1. Copy `detectors/rfdetr.py` to `detectors/yolo.py` and change the inside of the three functions.
2. In `detection/settings.py`, set `DETECTOR = "yolo"` and a new `RUN` name.

Nothing else changes: preparing the data, predicting and grading work the same for every detector.

## Change the tracker

Every file in `tracking/trackers/` has the same two functions:

```
new()                       a fresh tracker, for one camera
update(tracker, boxes)      the boxes of the next frame in, (x1, y1, x2, y2, score) each;
                            the cars it follows out, (track_id, x1, y1, x2, y2) each
```

To try another tracker (for example ByteTrack):
1. Copy `trackers/botsort.py` to `trackers/bytetrack.py` and change the inside of the two functions.
2. In `tracking/settings.py`, set `TRACKER = "bytetrack"`.

`BOXES` in the same file says which boxes are tracked: `"labels"` (the perfect boxes from the answer key) or the name of
a detection run.

## Change the ReID model

Every file in `reid/models/` has the same three functions:

```
train(run_dir)                       train on the training photos, save everything in run_dir
load(run_dir)                        the model trained in run_dir; the untrained one if run_dir has none
fingerprints(model, images, cams)    one fingerprint per photo (cams: 0-3 for cam01-cam04)
```

To try another model: copy `models/transreid.py`, change the inside of the three functions, and in
`reid/settings.py` set `MODEL` and a new `RUN` name.

## Change the matcher

Every file in `matching/matchers/` has the same function:

```
match(tracks, fingerprints)    tracks: cam, track_id, first and last frame; fingerprints: one row per track;
                               out: one vehicle ID per track
```

To try another matcher: copy `matchers/greedy.py`, change the inside of `match`, and in `matching/settings.py` set
`MATCHER`. `TRACKS` in the same file says which tracks are matched: `"labels"` (the perfect tracks from the answer key)
or the name of a tracking run.

## Save and share

New results go to DagsHub in this order (the data before the pointer to it):
```
dvc add runs/<run>
git add runs/<run>.dvc
git commit -m "..."
dvc push -j 4 runs/<run>.dvc    (name the run: a plain "dvc push" once skipped new runs)
git push
dvc status -c       ("in sync" means everything is online)
```
Teammates get everything with `git pull` and `dvc pull`.

**MLflow on DagsHub (the Experiments page):** in the terminal, set three variables, then run
`python detection/log_to_mlflow.py` or `python reid/log_to_mlflow.py`:
```
$env:MLFLOW_TRACKING_URI = "https://dagshub.com/Udhay/vehicle_reid.mlflow"
$env:MLFLOW_TRACKING_USERNAME = "Udhay"
$env:MLFLOW_TRACKING_PASSWORD = "<your DagsHub token>"
```
On Linux it's `export NAME=value`. Never put the token in a file.

## Results

Baselines: each stage in its simplest working form, default settings. Each is tested once, after all choices are made
on val.

**Detection** (moving cars on the road, confidence 0.5, mAP measured the COCO way)

| Run | Split | mAP@0.5 | Precision | Recall |
|---|---|---|---|---|
| rfdetr_medium_1280 | val | 0.978 | 0.929 | 0.957 |
| rfdetr_medium_1280 | test | 0.982 | 0.930 | 0.968 |

All cars (parked included): val 0.967, test 0.977.

**Tracking** (BoT-SORT with its default settings on the detector's boxes; tracked cars on the road, tracker boxes on
other cars such as parked ones left out)

| Run | Split | IDF1 | MOTA | ID switches | Cars |
|---|---|---|---|---|---|
| botsort_on_rfdetr_medium_1280 | val | 0.808 | 0.854 | 74 | 165 |
| botsort_on_rfdetr_medium_1280 | test | 0.823 | 0.858 | 94 | 239 |
| botsort_on_rfdetr_medium_1280 + stitch.py | val | 0.876 | 0.855 | 30 | 165 |
| botsort_on_rfdetr_medium_1280 + stitch.py | test | 0.882 | 0.859 | 38 | 239 |

On the perfect label boxes the same tracker reaches IDF1 0.993 (val): most of the drop comes from detector mistakes.

Stitching joins the pieces of a car that is hidden behind the monument for a moment: a track that ends is joined to
one that starts at most 30 frames later, within 4 box widths of where it would be. Settings chosen on val.

ByteTrack on YOLOv9 (Carina) has two saved runs: `bytetrack_default_on_yolov9c_1280` with the default settings in
`tracking/trackers/bytetrack.py` (IDF1 val 0.823, test 0.841), and `bytetrack_on_yolov9c_1280`, which the pipeline
comparison in `matching/README.md` uses (most likely the tuned settings MATCH 0.9, LOST 2 s: IDF1 val 0.814, test 0.836).

**ReID** (photos cut from the label boxes; each query photo's vehicle must be found on another camera)

| Run | Split | mAP | Rank-1 |
|---|---|---|---|
| transreid_imagenet (not trained for ReID) | val | 0.220 | 0.375 |
| transreid_256 | val | 0.936 | 0.975 |
| transreid_256 | test | 0.829 | 0.909 |

TransReID (ViT-Base with camera embedding and jigsaw parts), the authors' VeRi-776 settings, 120 epochs. Val reached
its level after 10–20 epochs. Test is harder than val: 76 vehicles instead of 40, and a gallery twice as big.

**Matching** (greedy: tracks on neighbouring cameras, the second starting 20–65 s after the first ends, most similar
pair first, similarity at least 0.70, chosen on val; IDF1 over all 4 cameras)

| Tracks | Split | No matching | Matching | Vehicles (true / guessed) |
|---|---|---|---|---|
| labels (perfect tracks) | val | 0.806 | 0.975 | 124 / 124 |
| labels (perfect tracks) | test | 0.718 | 0.967 | 151 / 155 |
| botsort_on_rfdetr_medium_1280 | val | 0.660 | 0.776 | 124 / 287 |
| botsort_on_rfdetr_medium_1280 | test | 0.608 | 0.787 | 151 / 306 |

"No matching" = every track counted as its own vehicle. Our own tracks are graded like tracking: on the road, tracker
boxes on other cars such as parked ones left out (with all boxes: val 0.451, test 0.462). Most of the gap to the perfect
tracks comes from broken tracks (328 on val instead of 165): the matcher only joins tracks on neighbouring cameras.

## The data

| Split | Frames | Pictures | Use |
|---|---|---|---|
| train | 1801–6750 | 1,980 | train |
| val | 1–1350 | 540 | check progress, choose settings |
| test | 7201–9000 | 720 | final score, once |

The pictures are every 10th frame of each block. The gaps between the blocks (30 s) belong to no split, so no
moving car is in two splits. About half the boxes are parked cars. All details are in `dataset/README.md`.

ReID photos: 225 training vehicles, 40 val and 76 test, following the same time blocks (details in `dataset/README.md`).
