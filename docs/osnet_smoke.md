# Small OSNet smoke check on Mac

Goal: read a small CSV, preview four real vehicle crops, and produce four
embeddings. These commands do not perform training, quality evaluation, or
cross-camera matching.

The check uses CPU inference, two compute threads, batches of two images, and
OSNet x0.25. This compact variant is for the initial check; the final model
choice remains open. Input size: **256 pixels wide × 128 pixels high**.
Output: 512 numbers per image, normalized to unit length.

## Environment

From the repository root, using Python 3.12:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-osnet-smoke.txt
```

The `.venv` environment stays inside the project and is excluded from Git.

## Four images and a CSV

```bash
.venv/bin/python -m src.reid.prepare_smoke \
  --archive ../multi-camera-vehicle-re-identification-in-roundabouts/data/RoundaboutHD.zip
```

The command reads the archive index and extracts **exactly four JPEGs**, without
extracting any videos. It leaves the source archive unchanged and writes
`data/interim/osnet_smoke/samples.csv` and `images/`. It selects two original
file IDs, each from two cameras, using only frames 1801–6750 from the original
`train_images` folder.

This manifest is **not** the shared `outputs/reid_split/gt/crops.csv`, which has
now been reproduced locally and verified against its recorded DVC checksum
(see `docs/reid_data_check.md`). `file_id` comes from the image filename and is not
the corrected `vehicle_id`. Selecting a time window does not guarantee that
a vehicle belongs to the ReID training split. Rows therefore use
`purpose=smoke_only`, with no train/val/test assignment or quality metrics.
Future training and model comparisons must use the shared corrected split.

## Pretrained weights

The check uses the [official ImageNet checkpoint from the OSNet author](https://huggingface.co/kaiyangzhou/osnet/blob/a5c5cc037c24235cda3b21085b93ad77c9616224/osnet_x0_25_imagenet.pth),
approximately 3 MB. It has not been fine-tuned to recognize RoundaboutHD vehicles.

```bash
mkdir -p models/reid/osnet_smoke
curl -fL -o models/reid/osnet_smoke/osnet_x0_25_imagenet.pth \
  https://huggingface.co/kaiyangzhou/osnet/resolve/a5c5cc037c24235cda3b21085b93ad77c9616224/osnet_x0_25_imagenet.pth
```

The SHA256 checksum is verified at runtime:
`f54941a66bad4ddd07f2907f498c810ce639ce7a1abeaf2a151f8da118d84693`.
The architecture comes from the official Torchreid repository at a pinned
commit; see `third_party/deep_person_reid/README.md`.

## Run the smoke check

```bash
.venv/bin/python -m src.reid.smoke_osnet
```

Results are saved in `outputs/osnet_smoke/` (excluded from Git):

- `preview.jpg` — four images labeled with original file IDs, cameras, and frames.
- `samples.csv` — the input rows in the same order as the embeddings.
- `crop_embeddings.npz` — an `emb` array of shape `(4, 512)` and corresponding `path` values.
- `report.json` — inference time, peak process memory, and check settings.

These are **crop** embeddings, not track embeddings, so the file is stored
separately from `outputs/reid/<run>/<cam>.npz`. Peak memory covers the entire
Python process, including libraries; inference time excludes the initial
PyTorch import. Producing embeddings confirms that the code runs, but does
not establish ReID quality.

Stop after this check. Training and matching are separate future steps.

## Optional small retrieval preview

Once the shared split is available, this separate command compares one query
from cam01 with 24 different vehicles from cam02, using **training images only**:

```bash
.venv/bin/python -m src.reid.preview_osnet_retrieval
```

Selection uses seed 42 before inference. Each vehicle/camera is represented by
its middle crop; the gallery contains one true match and 23 other vehicles.
The model uses CPU, two threads, and batches of two. Only the current batch's
images are loaded for inference. No weights are updated.

Results are saved under `outputs/osnet_retrieval_preview/`:

- `retrieval.jpg`: query, ground-truth match, and the top five retrieved images.
- `selected_images.csv`: the fixed selection with corrected vehicle identities.
- `ranked_gallery.csv`: all 24 candidates and cosine similarities.
- `report.json`: the true match's rank, timing, and peak process memory.

This is an illustration, not a benchmark: the gallery is small and deliberately
contains a true match. Cosine similarity is not a probability. The labels are
used to select the example and check the ranking, not as inputs to OSNet.

To inspect four additional queries against the same gallery (29 images total):

```bash
.venv/bin/python -m src.reid.preview_osnet_retrieval --queries 5
```

The original query is retained, and four more are selected with the same fixed
random generator before inference. Their true matches are already in the
24-image gallery. Results go into `outputs/osnet_retrieval_preview/five_queries/`,
including `overview.jpg`, individual top-five previews, ranked CSVs, and a report.
Counts of correct choices describe these five examples only, not dataset accuracy.

## Optional single training-step resource probe

```bash
.venv/bin/python -m src.reid.probe_osnet_training
```

This explicitly performs **one disposable training step**, using four train
images (two vehicles, two cameras each), CPU, and two compute threads. The
ImageNet backbone is loaded and a new classifier is created for the 225 train
identities. The step computes ID and triplet losses, backpropagates, clips
gradients, and makes one SGD update. It verifies that both backbone and classifier
weights changed in memory. This is not a training run or an accuracy evaluation.

A separate worker exits after the step. The parent kills it if it runs longer
than 30 seconds, including imports. A worker thread checks peak resident memory
every 50 ms and terminates the worker if it exceeds 1,024 MiB. This is a sampled
process-memory guard, not a hard allocation cap; a brief overshoot is possible.
The guard does not measure other applications or whole-system memory pressure.

Only `selected_images.csv` and `report.json` are written, under
`outputs/osnet_training_probe/` (excluded from Git). The source checkpoint is
checked before and after the step. No updated weights are saved, and validation
and test images are not used. There is no automatic continuation to more steps.
