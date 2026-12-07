# vehicle_reid: manual detection and tracking

Following vehicles on the RoundaboutHD dataset: 4 roundabout cameras, 3840×2160, 15 fps, 10 minutes each.
Built stage by stage, each one first as a simple working baseline. Detection and tracking are done; ReID, matching
across cameras and trip counting come next. The progress report (`reports/project_progress_2026-12-04.pdf`, kept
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
runs/                   trained models and results, one folder per run (DVC)
  rfdetr_medium_1280/               the detector: model, predictions, boxes on every frame
  botsort_on_rfdetr_medium_1280/    the tracker's output on the detector's boxes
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

Settings are chosen on val; test is scored once per model, at the end.

**On the GPU computer:**
1. Copy the code there: drag the `detection/` folder over the VS Code tunnel, or run `python detection/make_transfer.py`
   and copy `transfer.zip` (it also holds the training data).
2. Start long jobs so they keep running when the connection drops, and log every line straight away:
   `nohup python -u detection/train.py > train.log 2>&1 &`
3. Copy the run folder `runs/<run>/` back here, without the big `*.ckpt` files.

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

## Save and share

New results go to DagsHub in this order (the data before the pointer to it):
```
dvc add runs/<run>
git add runs/<run>.dvc
git commit -m "..."
dvc push            (add -j 4 if some uploads fail with "502 Bad Gateway")
git push
dvc status -c       ("in sync" means everything is online)
```
Teammates get everything with `git pull` and `dvc pull`.

**MLflow on DagsHub (the Experiments page):** in the terminal, set three variables, then run
`python detection/log_to_mlflow.py`:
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

## The data

| Split | Frames | Pictures | Use |
|---|---|---|---|
| train | 1801–6750 | 1,980 | train |
| val | 1–1350 | 540 | check progress, choose settings |
| test | 7201–9000 | 720 | final score, once |

The pictures are every 10th frame of each block. The gaps between the blocks (30 s) belong to no split, so no
moving car is in two splits. About half the boxes are parked cars. All details are in `dataset/README.md`.
