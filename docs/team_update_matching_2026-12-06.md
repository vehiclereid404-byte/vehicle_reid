# Team update: OSNet ReID + cross-camera matching (draft, Dec 6, 2026; not sent)

**Ready (branch `reid/osnet-cross-camera`, not committed yet)**
- OSNet x0.25, 1 epoch on CPU: ReID val mAP 0.638 / Rank-1 0.825 (crop level).
- Track embeddings for the 160 val gt tracks that have images (`outputs/reid/<run>/<cam>.npz`, contract format).
- Matching baseline behind the shared `Matcher` interface: appearance similarity + a travel-time window per camera
  pair (fitted on the train window), at most one track per camera per vehicle, no chain merges, tracks may stay
  unmatched, deterministic. Details: `src/matching/README.md`.

**Results (val frames 1–1350, gt tracks, all 4 cameras; threshold chosen on the same val window = development numbers)**
- Cross-camera IDF1 **0.965**, against 0.806 when every track stays alone and 0.915 with appearance only.
- Link precision 0.85 (35/41), link recall 0.88 (35/40).
- 165 tracks → 124 vehicles. Errors: 6 wrong merges (one is actually right, see the gt note below) and 5 missed links.
- Limits: 90-s window, 40 true links; only 2-camera groups; crops are ReID-subset images, not video cuts; test untouched.

**For data/evaluation: please review**
- New scorer `src/evaluation/mtmc_eval.py` in your folder: multi-camera IDF1 (Ristani), exact assignment, checked
  against brute force and networkx. It scores **gt tracks only**, not predicted boxes yet. Please agree on its
  protocol or move it under your ownership.
- gt issue: prepare's `outputs/matching/gt/global_ids.csv` still gives id 644 to two vehicles (cam03 526 and cam04 81
  are vehicle 87), and has 161 vs 78 for one vehicle. `reid_split` already fixes this (contract, "Identity fixes"),
  prepare does not. `mtmc_eval` reports both views. Can the fixes go into prepare?
- Test lock: `--unlock-test` is now required in `reid_eval`, `osnet_eval`, `embed_tracks`, `matching.run`, `mtmc_eval`.
  `cut_track_crops` and `reid_track_eval` are unchanged (Simon's).

**Needed from ByteTrack (Carina)**
- ByteTrack val tracks (frames 1–1350, then test once at the end) in the contract format
  `outputs/tracks/bytetrack/<cam>.csv`: `frame,track_id,x,y,w,h,score,cls` (1-based frames, 4K pixels, x,y = top-left).
  Your branch writes `frame,track_id,x1,y1,x2,y2`. A small converter is enough; please keep the score if you have it.
- The run in DVC (today only BoT-SORT is), plus the detector run name and the tracker settings (MATCH 0.9, LOST 2 s).
- Then I set `params.yaml` `matching.input: bytetrack`. No second pipeline.

**Videos / frames / crops for predicted tracks**
- ReID-subset images exist only for gt boxes, so ByteTrack tracks need crops cut from the 4K videos
  (`data/raw/RoundaboutHD`, all 4 cameras, val window frames 1–1350; test later). Up to 8 crops per track,
  about 6 s per camera. Whoever has the videos runs `src/reid/cut_track_crops.py`. It still needs a window option and
  a `bytetrack` entry; I'll add those.

**Still to build for predicted tracks**
- Same-camera fragments: one vehicle split into several tracks on one camera. Today only one piece can join a vehicle;
  we need a joining rule (no time overlap, short gap, high similarity).
- Scoring predicted boxes: per-frame IoU ≥ 0.5 assignment to gt, unmatched predicted boxes as false positives,
  parked filter and masks on both sides. `mtmc_eval` does not do this yet.
- Parked cars and false tracks from the detector: check how they behave on val.

**For OD: format of `outputs/matching/<run>/global_ids.csv`**
- Columns `cam,track_id,global_id`, one row per track of the tracking run named in `params.yaml` `matching.input`
  (`gt` now, `bytetrack` later), including unmatched tracks. Read it with `src/common/io.py`.
- Rows with the same `global_id` are one vehicle; at most one track per camera. The camera order of a vehicle comes from
  the tracks' first frames in `outputs/tracks/<run>/<cam>.csv`.
- Predicted ids are 1..N. Unlike gt, `global_id ≥ 10000` does **not** mark single-camera vehicles; a global id with
  one row does.
