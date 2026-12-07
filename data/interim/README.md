# data/interim

Intermediate data that the pipeline makes from `data/raw`. Not in git: each folder is either a DVC stage output
(`dvc.yaml`) or added with `dvc add` (a `<folder>.dvc` file next to it). Get a folder with `dvc pull <name>`.

| Folder | Made by | In DVC as | Contents |
|---|---|---|---|
| `splits/`, `coco/` | stage `det_split` | `dvc.yaml` | time windows and detection labels, see `docs/pipeline_contract.md` |
| `frames/` | stage `frames` | `dvc.yaml`, `cache: false` (not on DagsHub; rebuild with the videos) | extracted detection frames |
| `calib/` | stage `calib` | `dvc.yaml` | Hailo int8 calibration lists |
| `track_crops/` | `python -m src.reid.cut_track_crops` | `track_crops.dvc` | vehicle crops cut from the videos along the tracks (ReID input) |
| `track_gt_ids/` | `python -m src.evaluation.assign_gt_ids` | `track_gt_ids.dvc` | gt identity of each predicted track (for scoring) |
| `track_crops_val/` | `python -m src.reid.cut_track_crops --window val --tracks-run <run> ...` | not yet (rebuild with the videos) | val-window crops cut from the videos for a tracking run (now: 3 ByteTrack tracks of cam02, a check); see `docs/bytetrack_integration.md` |
| `track_crops_val_bytetrack/` | `python -m src.reid.cut_track_crops --window val --tracks-run bytetrack_on_rfdetr_medium_1280_val ...` | not yet (rebuild with the videos) | all 320 ByteTrack val tracks, 4 cameras, 2,483 crops (32 MB); see `docs/bytetrack_integration.md` §5 |
| `track_crops_val_yolo_bytetrack/` | `python -m src.reid.cut_track_crops --window val --tracks-run bytetrack_on_yolov9c_1280_val ...` | not yet (rebuild with the videos) | all 295 tracks of ByteTrack on YOLOv9, val, 2,293 crops; see `docs/bytetrack_integration.md` §6b |
| `track_crops_subset/` | `python -m src.reid.subset_track_crops` | not yet (rebuilds in seconds) | val-window crop index for gt tracks, pointing at existing ReID-subset images (`index.csv`, same schema as `track_crops/`), and `skipped.csv`; see `src/reid/README.md` |

```
dvc pull data/interim/track_crops.dvc data/interim/track_gt_ids.dvc
```

## track_crops/ (72 MB, 4,834 JPGs)

Crops for the ReID stage, so that a ReID model can embed tracks **without the 4K videos**.

- **Window:** test only, frames 7201–9000 (`params.yaml` `det_split.windows.test`). The ReID model is trained on the train window.
- **Track sets:**
  - `gt/`: the annotated tracks, `outputs/tracks/gt/<cam>.csv` (239 tracks).
  - `botsort/`: RF-DETR Medium 1280 + BoT-SORT from branch `manual_tracking`,
    `runs/botsort_on_rfdetr_medium_1280/test/<cam>.csv` (395 tracks, including parked cars).
- **Layout:** `<tracks>/<cam>/<track_id>_<frame:06d>.jpg`. Frames are 1-based, as in the SCT ground truth.
- **`index.csv`:** `tracks,cam,track_id,frame,w,h,path`, one row per crop. `path` is repo-relative.
- **How the crops are chosen:**
  - Up to 8 boxes per track: the track is cut into 8 equal pieces and the middle box of each piece is taken.
    This skips the first and last box, where the vehicle is entering or leaving the picture.
  - Boxes of at least 47×35 px are preferred; that is the smallest crop in the ReID subset.
  - Short tracks have fewer than 8 crops.
- **How a crop is cut:** `img[int(y1):int(y2), int(x1):int(x2)]` from the 4K frame, clipped to the image. This is the same
  rule the ReID subset uses. JPEG quality is 95.
- **Checked:** the frames line up exactly; a cut gt box differs from the matching ReID-subset crop by 2.4 grey levels,
  against about 20 one frame off.
- **Rebuild (needs the videos):** `python -m src.reid.cut_track_crops [cam01 …]`, about 6 s per camera.
  The tracker tracks are read from `../manual_tracking` (a worktree of that branch) until tracking writes the
  contract's `outputs/tracks/<run>/`.

## track_gt_ids/ (one CSV per tracker run)

`botsort.csv`, one row per predicted track in the test window:
`cam,track_id,frames,gt_track_id,matched_frames,overlap,global_id,vehicle_id,status`

- **How it's made:**
  1. On every frame, predicted and gt boxes are paired one-to-one by IoU ≥ 0.5 (greedy, highest IoU first).
  2. A predicted track gets the gt track it is paired with most often.
  3. That gt track gives `global_id` (`outputs/matching/gt/global_ids.csv`) and `vehicle_id` (the ReID split's corrected
     identity, else `global_id`).
- **`overlap`** = `matched_frames / frames`.
- **`status`:**
  - `ok`: overlap ≥ 0.5 (308 tracks).
  - `low_overlap`: below 0.5. No label; probably a track that jumped between vehicles (6 tracks).
  - `no_overlap`: never paired with a gt box. No label; mostly parked cars, which the SCT ground truth leaves out (81 tracks).
- **Used by:** `src/evaluation/reid_track_eval.py --labels …` (ReID scores on predicted tracks).
  The matching stage can use it the same way to score global ids on predicted tracks.
