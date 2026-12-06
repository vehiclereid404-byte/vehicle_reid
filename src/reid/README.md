# ReID stage: what has been done so far (Dec 4–5, 2026, branch `reid/build-split`)

Goal of the stage: one embedding per track, `outputs/reid/<run>/<cam>.npz`
(`track_id` (N,), `emb` (N, D) float32, L2-normalised; see `docs/pipeline_contract.md`).

## Dec 4: train the crop model on Kaggle (TransReID, step by step)

Notebook `notebooks/4.1-sh-kaggle-reid.ipynb`, Kaggle T4 GPU. Inputs: the ReID crops and the ID-disjoint split
`outputs/reid_split/gt/crops.csv`. One part per addition, scored on **val** after each part; **test** only once at the end.
All parts use 4 epochs (train accuracy ~99%).

| Part | Adds | val mAP / Rank-1 |
|---|---|---|
| 1 | ImageNet ViT-B/16 (`vit_base_patch16_224`), no training (baseline) | Rank-1 ≈ 50% |
| 2 | Training: ID loss, BNNeck, augmentation, warmup + cosine LR, AMP | 0.912 / 95.0% |
| 3 | P×K sampler (16 vehicles × 4 crops) + triplet loss | 0.910 / 97.5% |
| 4 | 256×256 input + overlapping patches (stride 12) | 0.910 / 96.3%, 2.3× slower |
| 5 | SIE: learned camera embedding | later |
| 6 | JPM: jigsaw branch, 4 local features (= full TransReID) | later |

- Chosen: **part 3** (224 px, stride 16). Part 4 gives the same val mAP but is 2.3× slower.
- **Test** (164 queries, 76 vehicles, 9,874 gallery crops): **mAP 0.792, Rank-1 88.4%, Rank-5 93.3%**. No tuning on test from here on.
- Val has only 40 vehicles (1 query = 1.25 points), so differences of 1–2 points can be chance.
- Checkpoint: `models/reid/transreid_s3/best.pt` (state_dict, ~330 MB; training history in `history.csv` next to it).
  On DagsHub: `dvc pull models/reid/transreid_s3.dvc`.

## Dec 5: ReID on tracks (run locally, Apple M1 GPU `mps`)

Decisions:
- The tracking stage delivers boxes only (no crops), so ReID cuts its crops from the 4K videos.
- Embed the **gt tracks** and the **tracker's tracks** (branch `manual_tracking`: RF-DETR Medium 1280 + BoT-SORT) in one pass.
  The gt tracks give the track-level score and the baseline; the difference shows what detection and tracking errors cost.
- **Test window only** (frames 7201–9000): the model was trained on the train window.

| # | Step | Result |
|---|---|---|
| 1 | **Inputs.** Videos at `data/raw/RoundaboutHD/imagesc00X/video.mp4` (symlinks to the shared-drive copies are fine). Tracker tracks: `git worktree add ../manual_tracking origin/manual_tracking`, then `dvc pull runs/botsort_on_rfdetr_medium_1280.dvc` there (the worktree needs its own DagsHub credentials in `.dvc/config.local`, else DagsHub answers 401, which DVC reports as "missing cache files"). | Their boxes are 4K px and frames 1-based (best IoU with gt 0.92 on the same frame, 0.80 at ±1). x2 reaches 3851, so boxes are clipped to the image. Test: 395 predicted tracks vs 239 gt tracks (parked cars, broken tracks). |
| 2 | **Port the model.** `transreid.py`: `ReIDNet` (same layers as notebook cell 2.3, so the state_dict loads) and `TransReIDStep3(ReIDModel)`: BGR→RGB, 224 bicubic, mean/std 0.5, BNNeck output, L2-normalised. Scorer `src/evaluation/reid_eval.py` (`score`, mAP + Rank-1/5/10). | Test split locally: mAP 0.791, Rank-1 87.8% (Kaggle 0.792 / 88.4%; 1 query differs: cv2 vs PIL resize, fp32 vs fp16). ~39 crops/s on mps. |
| 3 | **Cut crops.** `cut_track_crops.py`: read frames 7201–9000 once per camera; K = 8 boxes per track (middle of 8 equal pieces, so entry/exit boxes at the image edge are skipped; boxes ≥ 47×35 preferred, the smallest ReID-subset crop); crop `img[int(y1):int(y2), int(x1):int(x2)]` as in the ReID subset. → `data/interim/track_crops/<tracks>/<cam>/<track_id>_<frame>.jpg` + `index.csv`. | 4,834 crops (gt 239 tracks / 1,907 crops, botsort 395 / 2,927), 72 MB, ~6 s per camera. Seeking to frame 7201 is frame-accurate (diff to the ReID-subset crop 2.4 grey levels vs ~20 at ±1). |
| 4 | **Embed tracks.** `embed_tracks.py`: embed every crop, average per track, L2-normalise again. → `outputs/reid/transreid_s3_gt/`, `outputs/reid/transreid_s3_botsort/`. | 4,834 crops in 118 s on mps; (N, 768) float32, norm 1. |
| 5 | **Score gt tracks.** `src/evaluation/reid_track_eval.py`: each track is a query against the other cameras' tracks (`cross_only=True`). Label = corrected `vehicle_id` of the ReID split, else `global_id`. | 164 queries, 76 vehicles: **mAP 0.947, Rank-1 93.9%, Rank-5 97.6%** (crops: 0.791 / 87.8%). Contract-style gallery (same-camera tracks of other vehicles included): 0.942 / 93.9%. |
| 6a | **Give tracker tracks a gt identity.** `src/evaluation/assign_gt_ids.py`: per frame, pair predicted and gt boxes one-to-one by IoU ≥ 0.5 (greedy, highest IoU first); a predicted track gets the gt track it is paired with most often, if that covers ≥ 50% of its frames. → `data/interim/track_gt_ids/botsort.csv`. Reusable for scoring matching. | 395 tracks: 308 `ok` (median overlap 0.97), 81 `no_overlap` (mostly parked cars, many the full 1,800 frames), 6 `low_overlap`. 163 of 164 gt query tracks covered; 67 gt tracks are split into 2+ predicted tracks. |
| 6b | **Score tracker tracks.** `reid_track_eval.py --labels data/interim/track_gt_ids/botsort.csv`. Unlabelled tracks stay in the gallery as distractors. | 205 queries: **mAP 0.919, Rank-1 92.2%, Rank-5 97.1%** (gt 0.947 / 93.9%). Whole tracks 0.941 / 95.8% (as good as gt); pieces of broken tracks 0.888 / 87.2% (median 95 frames vs 222); without distractors 0.922. **The cost comes from broken tracks, not from parked cars or false boxes.** |

Scores are in `reports/metrics/reid_tracks_transreid_s3_{gt,botsort}.json`.

### Findings for other stages
- **Data:** likely Multi_CAM error. cam01 track 510 (global 641, frames 8858–8983) is a black sedan, the same as cam02
  track 377 (global 20377, similarity 0.92), not the grey SUV of cam02 track 383 (global 641, similarity 0.19).
  Candidate for the identity fixes in `src/data/reid_split.py`.
- **Tracking:** broken tracks are what costs ReID most (see 6b).
- **Tracking format:** `manual_tracking` writes `runs/…/<split>/<cam>.csv` with `x1,y1,x2,y2` and no `score`/`cls`,
  not the contract's `outputs/tracks/<run>/<cam>.csv`. `cut_track_crops.py` reads it from `../manual_tracking` for now.

## Run it

All results are on DagsHub, so you don't need to rerun anything to use them:
```
dvc pull models/reid/transreid_s3.dvc outputs/reid.dvc data/interim/track_crops.dvc data/interim/track_gt_ids.dvc
```
`data/interim/README.md` describes the crops and the gt-id table. To rerun: the videos are needed for step 3 only,
and the tracker tracks in `../manual_tracking`. These commands reproduce the committed test-window TransReID numbers;
since Dec 6 the test window is locked in `reid_eval`, `osnet_eval`, `embed_tracks` and `cut_track_crops`, hence
`--unlock-test`. `reid_track_eval` (scores whatever run it is given) has no lock.
```
python -m src.evaluation.reid_eval --weights models/reid/transreid_s3/best.pt --split test --unlock-test   # crop score (check of the port)
python -m src.reid.cut_track_crops --unlock-test                                 # crops, all cameras (~30 s)
python -m src.reid.embed_tracks --weights models/reid/transreid_s3/best.pt --unlock-test          # outputs/reid/transreid_s3_*/
python -m src.evaluation.reid_track_eval --run transreid_s3_gt
python -m src.evaluation.assign_gt_ids --tracks botsort
python -m src.evaluation.reid_track_eval --run transreid_s3_botsort --labels data/interim/track_gt_ids/botsort.csv
```

## Dec 6: OSNet x0.25 track embeddings on the val window (branch `reid/osnet-cross-camera`, Mac CPU)

Model: `models/reid/osnet/mac_epoch1_resume_01/best.pt`, the current OSNet baseline after one epoch
(crop-level val mAP 0.638 / Rank-1 82.5%, see `docs/osnet_training.md`). Weights unchanged (SHA-256 checked before and after).
No test data used.

**How a track gets its embedding:** `cam` → gt `track_id` (`outputs/tracks/gt/<cam>.csv`) → up to 8 crops of that
track, each a box at a 1-based frame → each crop embedded by OSNet (512-d, unit length) → mean over the track's crops →
normalised to unit length again → one row of `outputs/reid/<run>/<cam>.npz` (`track_id`, `emb`).

**Where the crops come from.** The reference path (`cut_track_crops.py`) cuts crops from the 4K videos, and only for the
test window. The videos are not on this Mac and test stays locked, so the val window (frames 1–1350) uses the images that
already exist in the ReID subset instead:

| | `cut_track_crops` (reference) | `subset_track_crops` (used here) |
|---|---|---|
| Source | 4K video frames | existing ReID-subset JPGs (no copies made) |
| Window | test 7201–9000 | val 1–1350 |
| Crop rule | `img[int(y1):int(y2), int(x1):int(x2)]` | the same rule (subset crops sit on the gt box of the same cam/frame/track, size within 1 px, checked) |
| Frames per track | `pick_frames`: 8 spread over the whole track, boxes ≥ 47×35 preferred | the same `pick_frames`, but only among frames that have a subset crop |
| Index | `data/interim/track_crops/index.csv` | `data/interim/track_crops_subset/index.csv`, same schema |

Only `path,cam,frame,track_id,w,h` of `crops.csv` are read to build the index; `global_id`, `vehicle_id` and `split`
are not used as inputs. The val window holds no ReID training vehicle; every index crop is `val` or `excluded` (checked).

| # | Step | Result |
|---|---|---|
| 1 | **Inputs.** `outputs/tracks/gt/<cam>.csv`: 165 gt tracks in the val window. 9,174 subset crops in the window, all files present, all on their gt box. | 160 tracks have crops. The subset covers part of each track's life: median 63% (cam02) to 92% (cam03) of the frame span, minimum 10%. |
| 2 | **Index.** `python -m src.reid.subset_track_crops` → `index.csv` + `skipped.csv`. | 1,262 crops for 160 tracks (median 8 per track). 5 tracks skipped, none parked: cam02 57, cam03 93, cam04 62 end at the window edge (frame 1350); cam03 73 and 86 last 12 and 6 frames. Reason for all: no subset crop. |
| 3 | **Embed.** `embed_tracks.py` now takes `--model` (built with `src.common.config.build`), `--index`, `--tracks`, `--batch`, `--device`, `--threads`, `--limit-tracks`, and reads images in chunks of 64. TransReID defaults unchanged. | 1,262 crops in 8 s, CPU, 2 threads, batch 4, peak 357 MiB → `outputs/reid/osnet_x025_e1_val_gt/` (cam01 38, cam02 34, cam03 45, cam04 43 tracks). |
| 4 | **Check.** `check_track_embeddings.py`: schema, ids == index, finite, unit length, spot tracks' crops on their gt box, spot tracks recomputed from crops, save/load round trip. Small run first (`--limit-tracks 3`, 12 tracks), then all. | All checks pass on all cameras. Recomputed vs saved: max difference 0.0. Norm error ≤ 1.2e-7. `reports/metrics/reid_embed_check_osnet_x025_e1_val{check,}_gt.json`. |
| 5 | **Score (gt labels for scoring only).** `reid_track_eval.py --run osnet_x025_e1_val_gt`. | 80 queries, 40 multi-camera vehicles: cross **mAP 0.889, Rank-1 83.8%, Rank-5 95.0%, Rank-10 100%**; contract-style 0.861 / 80.0%. `reports/metrics/reid_tracks_osnet_x025_e1_val_gt.json`. |

Limits of these numbers:
- Val window, not test: not comparable with TransReID's track score (0.947 on test). Both models need the same window and crops.
- Subset crops cover part of each track, not the whole life as video cuts do; the subset may favour clear views.
- 80 queries: one query = 1.25 Rank-1 points.
- Only gt tracks. Tracker tracks (broken tracks, parked cars, false boxes) need crops cut from the videos.

Run it (seconds, CPU):
```
python -m src.reid.subset_track_crops
python -m src.reid.embed_tracks --model src.reid.osnet:OSNet --weights models/reid/osnet/mac_epoch1_resume_01/best.pt \
    --index data/interim/track_crops_subset/index.csv --tracks gt --run osnet_x025_e1_val --batch 4 --device cpu --threads 2
python -m src.reid.check_track_embeddings --run osnet_x025_e1_val_gt --index data/interim/track_crops_subset/index.csv \
    --model src.reid.osnet:OSNet --weights models/reid/osnet/mac_epoch1_resume_01/best.pt --spot 3
python -m src.evaluation.reid_track_eval --run osnet_x025_e1_val_gt
```
`data/interim/track_crops_subset/` and `outputs/reid/` are git-ignored and not in DVC yet; the index rebuilds in seconds.
`outputs/reid/osnet_x025_e1_valcheck_gt/` is the 12-track small check, not an input for matching.

## Next
- DVC: so far `dvc add` (checkpoint, `outputs/reid`, `data/interim/track_crops`, `track_gt_ids`). Turn these into a `reid` stage in
  `dvc.yaml` once tracking writes `outputs/tracks/<run>/`; set `params.yaml` `reid.model.class`.
- Notebook parts 5 (SIE) and 6 (JPM); a second ReID model (OSNet or ResNet50-IBN) for the Hailo-8L.

## Dec 6: ByteTrack (on RF-DETR) tracks, val window: small integration check

ByteTrack val tracks imported in the contract format (`outputs/tracks/bytetrack_on_rfdetr_medium_1280_val/`), crops cut
from the real cam02 video with the generalised `cut_track_crops` (`--window val --tracks-run ... --raw-dir ... --out
data/interim/track_crops_val --limit-tracks 3`), embedded with the same OSNet checkpoint and checked
(`check_track_embeddings` now checks crops against the boxes of the `--tracks` run). 3 tracks, all checks pass.
Then the full val window: all 4 videos, 320 tracks, 2,483 crops in `data/interim/track_crops_val_bytetrack/`,
embeddings `outputs/reid/osnet_x025_e1_val_all_bytetrack_on_rfdetr_medium_1280_val/`; all checks pass.
Details, commands and what is still needed: `docs/bytetrack_integration.md`.
