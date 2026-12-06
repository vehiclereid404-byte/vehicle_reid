# OSNet training: prepared code and bounded verification

The training code uses the corrected shared split, the original OSNet x0.25
architecture, and the same ReID scoring function as TransReID. No full training
run is started by preparing or importing these files.

## Environment and inputs

Use Python 3.12 and the existing local environment:

```bash
.venv/bin/python -m pip install -r requirements-osnet-train.txt
```

Required inputs:

- `outputs/reid_split/gt/crops.csv`, reproduced and checked as described in
  `docs/reid_data_check.md`.
- The crop images referenced by its `path` column.
- `models/reid/osnet_smoke/osnet_x0_25_imagenet.pth`, the verified official
  ImageNet checkpoint used in the earlier smoke checks.

`--csv`, `--data-root`, and `--weights` can point to copies on another machine.
`--data-root` must contain the same relative image paths as the CSV. Split
assignments and identity labels must stay unchanged.

## What the trainer does

1. Checks that vehicle IDs and identity groups do not cross split boundaries.
2. Uses `vehicle_id` as the label, mapped to consecutive class indices.
3. Loads training crops on demand, with a random horizontal flip, ImageNet
   normalization, and a fixed size of **256 wide x 128 high**.
4. Builds batches with P different vehicles and K crops of each vehicle.
   Short groups are padded by sampling their existing images. An epoch ends
   when fewer than P identities have remaining groups; some crops may be left
   for subsequent reshuffled epochs.
5. Optimizes ID cross-entropy with label smoothing plus batch-hard soft-margin
   triplet loss. The initial optimizer is Adam with cosine learning-rate decay.
6. Evaluates all validation queries/gallery crops after each full training epoch,
   with `src/evaluation/reid_eval.py:score`. The scorer's arithmetic and
   same-ID/same-camera exclusion rule are unchanged.
7. Saves `best.pt` when validation mAP improves, plus settings, history, and best
   metrics. Experiments are logged locally under `mlruns/`; no remote tracking
   service is used. MLflow's local file-store compatibility option is enabled
   explicitly for this lightweight workflow.

Initial, untuned settings live under `reid.training` in `params.yaml`: 10 epochs,
P=2, K=2 (four images per batch), learning rate 0.0003, and two CPU threads.
The model variant remains x0.25; other OSNet variants have not been compared.
No worker processes preload images. Only embeddings are retained for evaluation.

## Bounded code check

```bash
.venv/bin/python -m src.reid.osnet_train --smoke --run pipeline_check
```

This forces CPU and two training batches of four images, followed by a tiny
six-image validation subset (two queries, two positives, two distractors).
It also verifies that a saved checkpoint can be reloaded and produces the same
embeddings. Its displayed scores are **smoke-check scores**, not validation
results for the full dataset, and must not be used for model selection.

The worker has a 60-second timeout including imports, and a sampled 1 GiB
process-memory guard polled every 50 ms. A brief memory overshoot is possible;
the guard does not measure other applications or whole-system memory pressure.

Outputs are separated under `outputs/osnet_training_check/<run>/`. The saved
checkpoint contains `purpose=smoke`. The normal OSNet adapter rejects it unless
`allow_smoke=True` is explicitly supplied for development checks. It is not a
usable trained result. The source ImageNet weights are checked and preserved.

## Start a real run separately

### Resumable short segments on the Mac

Start a new one-epoch experiment:

```bash
.venv/bin/python -u -m src.reid.local_guarded_train --chunk --run mac_epoch1_resume_01
```

Continue the same experiment in a later segment:

```bash
.venv/bin/python -u -m src.reid.local_guarded_train --chunk --run mac_epoch1_resume_01 --resume
```

Each command runs one segment only. The worker stops normally after approximately
90 seconds and saves progress; the independent parent deadline remains 120 seconds.
Batch size is four, with two CPU threads and the same 1 GiB worker/system-memory
guards as the pilot below. A run lock prevents simultaneous segments of the same
experiment. No GPU is used. There is no automatic loop launching further segments.

`models/reid/osnet/<run>/last.pt` is atomically replaced every ten updates and at
normal exit. It includes weights, Adam state, scheduler state, Python/NumPy/Torch
random state, the epoch and next batch cursor, and accumulated loss/history.
Resume rejects changed split fingerprints, model/training settings, source weights,
PyTorch version or core training source code. An interrupted write preserves the
previous complete snapshot; a forced stop can lose updates after the last save.
The legacy pilot's inference-only `best.pt` cannot resume this experiment.

The CPU segment runner uses the same dataset, balanced sampler, losses, optimizer
settings and shared validation scorer as `osnet_train`. It directly fetches each
saved batch cursor without recreating a DataLoader iterator that consumes random
state. Validation and learning-rate scheduling occur after a complete epoch only.
If the segment finishes its training batches without sufficient time for validation,
the next invocation validates before any further update. This runner targets one
epoch; multi-epoch scheduling is not implemented here.

`last.pt` is progress, not the best validation-selected model. `best.pt` and
`history.csv` appear after full-epoch validation. `segment_report.json` records the
latest segment, and `segments.jsonl` keeps completed segment summaries. These
segments use local JSON/CSV/checkpoint logs rather than the other trainer's MLflow
records. Separate monitor logs live under
`outputs/osnet_training_check/<run>/segment_<timestamp>/`.

`--steps N` on the guarded command optionally limits a segment to N additional
updates for a small resume check. Tests compare uninterrupted and resumed weights,
Adam state, scheduler and random draws, and check that failed writes retain the
previous checkpoint. The Colab ZIP is a snapshot of the earlier code and does not
include this new local-only runner.

### Guarded first run on the Mac

```bash
.venv/bin/python -u -m src.reid.local_guarded_train --run mac_pilot_50_01
```

Choose a fresh run name. This runs 50 genuine training updates, four images per
batch, two CPU threads, then the full validation set. It requests a lower
scheduling priority where permitted; the sandbox may deny that optional request.
It is **not a complete epoch**. The report, checkpoint and history explicitly
record the step limit and incomplete epoch. No test images are used.

The worker has a sampled 1 GiB peak-RSS guard (50 ms polling); the parent enforces
a separate 120-second deadline. Every two seconds it checks macOS's system-wide
free-memory percentage and cumulative swap-out counter. It stops if the former
falls below 20%, swap-outs grow by more than 256 MiB, or monitoring fails.
These are conservative stop rules, not a guarantee of system responsiveness:
brief memory overshoots are possible, other applications affect system readings,
and the free percentage is not a measurement of physically unused RAM.
Temperature and the Activity Monitor pressure graph are not available here.

Training outputs go to `models/reid/osnet/<run>/`; monitoring reports, telemetry
and the training log go to `outputs/osnet_training_check/<run>/`.
The process is terminated and reaped on timeout, pressure, or interruption.
Stopping before validation and checkpoint writing finish may leave no checkpoint.
There is no optimizer-state resume; rerunning starts from ImageNet again.

### Full epochs

This command performs full epochs and has no smoke timeout or memory cap:

```bash
.venv/bin/python -m src.reid.osnet_train --train --run osnet_x025_v1 --device cpu
```

Choose the training machine before running it. On a suitable NVIDIA GPU,
`--device cuda` can be used, with batch settings such as `--identities 8 --crops 4`.
CUDA and MPS execution have not been verified by the local CPU code check.
Device selection is explicit; unavailable accelerators raise an error.

Each run name must be new: existing run directories are never overwritten.
The script saves inference checkpoints, not optimizer/scheduler state; automatic
resume is not implemented. Outputs go to `models/reid/osnet/<run>/`:

- `best.pt`: weights, class IDs, input size, split fingerprint, epoch and metrics.
- `settings.json`: recorded initial settings and environment versions.
- `history.csv`: training loss and validation scores after each epoch.
- `best_metrics.json`: metrics of the checkpoint selected by validation mAP.
- `report.json`: completion status, resource measurements, and checkpoint path.

The trainer never evaluates test images. DVC orchestration for training and
track embedding is not connected yet; final model publishing is a later step.

## Result: `mac_epoch1_resume_01`, one full epoch on the Mac

Completed on 2026-12-06 with the resumable segment command above. No settings or
code changed between segments; every resume passed the checkpoint compatibility
check (code hash `3bb6eded…`).

| Item | Value |
|---|---|
| Segments | 16 (15 training, 1 validation-only); one process at a time |
| Training updates | 6,966 = one full epoch, P=2 x K=2, CPU, 2 threads |
| Total segment time | about 21 minutes (excluding imports) |
| Worker peak memory | 455–544 MiB per segment (limit 1,024 MiB) |
| System free percentage, minimum | 40% (stop rule: below 20%) |
| Swap-out growth | 0 MiB in every segment (stop rule: above 256 MiB) |
| Monitor status | `completed` in all 16 segments; worker exited each time |
| Mean training loss, epoch 1 | 3.868 (running mean was 5.691 at step 1,000) |
| Test images used | 0 |

Validation (40 identities, 80 queries, 4,895 gallery crops), shared scorer
`src/evaluation/reid_eval.py:score`:

| Model | mAP | Rank-1 | Rank-5 | Rank-10 |
|---|---|---|---|---|
| Pilot `mac_pilot_50_02` (50 updates, separate experiment) | 0.192 | 0.400 | 0.450 | 0.500 |
| `mac_epoch1_resume_01`, epoch 1 | **0.638** | **0.825** | **0.888** | **0.913** |

The epoch-end value was reproduced exactly by reloading `best.pt` with the
standalone evaluator:
`reports/metrics/reid_osnet_mac_epoch1_resume_01_val.json`.

Notes for interpretation:

- These are crop-level validation scores. The TransReID files in `reports/metrics/`
  (`reid_tracks_transreid_*`) are track-level scores on the test window, so they are
  not comparable. A fair comparison needs both models scored on the same split and
  protocol.
- With 80 queries, one query changes Rank-1 by 1.25 points.
- `epochs=1` gives `CosineAnnealingLR(T_max=1)`, so the learning rate is now 0
  (cosine minimum). Resuming this run for more epochs would not update weights;
  further training needs a new run with a multi-epoch schedule.
- The PyTorch warning "`lr_scheduler.step()` before `optimizer.step()`" in the
  validation segment's log is expected: that process only validated, while all
  optimizer updates ran in earlier processes. It does not change the result.
- **Fixed as the current OSNet baseline (2026-12-06)** for track embeddings and
  matching; see `src/reid/README.md` (val track-level cross mAP 0.889 / Rank-1 83.8%).
- `best.pt` (inference weights plus validation metrics) is the candidate model;
  `last.pt` keeps the full resume state. The test split was not evaluated.

## Evaluate a chosen checkpoint

```bash
.venv/bin/python -m src.reid.osnet_eval \
  --weights models/reid/osnet/osnet_x025_v1/best.pt \
  --split val --output reports/metrics/reid_osnet_x025_v1_val.json
```

Only after model choices are fixed, use `--split test --unlock-test` with a separate output
file for the final test result. Existing report files are not overwritten.
The evaluation command streams images in batches and applies the shared
mAP/Rank-1/5/10 protocol. It does not update weights.

## Small automated checks

```bash
OMP_NUM_THREADS=2 .venv/bin/python -m unittest discover -s tests -p test_osnet_training.py -v
```

These check batch balance, short-identity sampling, leakage rejection, excluded
rows, triplet gradients, and a hand-computed example of the shared scorer.
