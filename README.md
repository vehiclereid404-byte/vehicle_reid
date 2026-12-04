# vehicle_reid: manual detection

Vehicle detection on the RoundaboutHD dataset: 4 roundabout cameras, 3840×2160, 15 fps, 10 minutes each.

## Setup

```
python -m venv .venv
.venv\Scripts\activate            (Linux: source .venv/bin/activate)
pip install -r requirements.txt
dvc pull                          (gets dataset/ and the trained runs in runs/)
```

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
detection/              the detector
  settings.py             paths, and which detector to use
  prepare_data.py         1. training data: pictures at half size, one class "vehicle" -> work/data/
  train.py                2. trains the detector -> runs/<run>/
  predict.py              3. boxes on the pictures of a split -> runs/<run>/predictions/
  evaluate.py             4. grades them: mAP@0.5, precision, recall
  predict_video.py        5. boxes on every frame of the videos, for the tracker -> runs/<run>/every_frame/
  check_evaluate.py       checks evaluate.py with fake boxes
  make_transfer.py        packs code + training data for another computer -> transfer.zip
  detectors/              one file per detector: rfdetr.py
tracking/               the tracker (follows each car within one camera)
  settings.py             which tracker, which boxes to track
  track.py                runs the tracker on every frame -> runs/<run>/<split>/<cam>.csv
  trackers/               one file per tracker (same idea as detectors/)
runs/                   trained models, one folder per run (DVC)
videos/                 the camera videos cam01.mp4 ... cam04.mp4, copied from the shared drive (not saved)
work/                   files the code makes (not saved)
```

## Run

```
python detection/prepare_data.py
python detection/train.py         (needs a GPU)
python detection/predict.py
python detection/evaluate.py
```

**Training on the GPU computer:**
1. Here: `python detection/make_transfer.py`, then copy `transfer.zip` to the GPU computer.
2. There: unzip it, `cd vehicle_reid`, create a `.venv`, `pip install -r requirements.txt`, then run `train.py` and
   `predict.py`.
3. Copy the run folder `runs/<run>/` back here, without the big `*.ckpt` files. Then run `evaluate.py` and
   `dvc add runs/<run>`.

## Change the detector

Every file in `detection/detectors/` has the same three functions:

```
train(data_dir, run_dir)    train, and save everything in run_dir
load(run_dir)               load the trained model
predict(model, image)       boxes in one picture: (x1, y1, x2, y2, score) in its pixels
```

To try another detector (for example YOLO):
1. Copy `detectors/rfdetr.py` to `detectors/yolo.py` and change the inside of the three functions.
2. In `settings.py`, set `DETECTOR = "yolo"` and a new `RUN` name.

Nothing else changes: preparing the data, predicting and grading work the same for every detector.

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

On the perfect label boxes the same tracker reaches IDF1 0.993 (val): most of the drop comes from detector mistakes.

## The data

| Split | Frames | Pictures | Use |
|---|---|---|---|
| train | 1801–6750 | 1,980 | train |
| val | 1–1350 | 540 | check progress, choose settings |
| test | 7201–9000 | 720 | final score, once |

The pictures are every 10th frame of each block. The gaps between the blocks (30 s) belong to no split, so no
moving car is in two splits. About half the boxes are parked cars. All details are in `dataset/README.md`.
