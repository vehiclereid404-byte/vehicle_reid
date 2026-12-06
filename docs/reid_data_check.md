# Reproducing and checking the shared ReID data

The team CSV is `outputs/reid_split/gt/crops.csv`. This is the corrected,
time-aligned split described in `docs/pipeline_contract.md`, not the four-row
smoke sample and not `data/processed/reid/crops.csv` from the earlier preparation.

When a downloadable copy is unavailable, the local RoundaboutHD archive can
reproduce the recorded split. The helper uses the existing preparation and split
functions and accepts the result only if the DVC directory checksum matches
`dvc.lock`. It does not choose new identities, splits, thresholds, or seeds.

## Reproduce from the local archive

Use the project's Python 3.12 environment:

```bash
.venv/bin/python -m pip install -r requirements-reid-data.txt
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 \
  .venv/bin/python -u -m src.reid.rebuild_shared_split \
  --archive ../multi-camera-vehicle-re-identification-in-roundabouts/data/RoundaboutHD.zip
```

This extracts 65,522 crop JPEGs (about 1.1 GB) and six small annotation files to
`data/raw/RoundaboutHD`. It reads and processes data on CPU; it never loads a
neural network or extracts videos. The source archive is unchanged. Individual
images are read one at a time during hashing and crop scanning.

Only the GT track and identity parts of `src/data/prepare.py` are needed.
Their output checksums must match the recorded inputs to `reid_split`:

| Data | Recorded DVC directory checksum |
|---|---|
| Original ReID crop folder | `0b01d68e2857c7f949ede5842fcc3ee2.dir` |
| GT tracks | `da91d61d45c353fbb1ba172af27a0092.dir` |
| GT global IDs | `e8e4cdb0b6fe0f73a919a6d8d8005287.dir` |
| Shared split (`crops.csv` + `checks.json`) | `45f7b3782cf1637c1e1649b69a385c35.dir` |

The locked GT tables use Windows CRLF line endings. On Mac, the helper restores
those line endings only when doing so produces the exact expected checksum.
The shared split CSV itself uses LF, as specified by its original writer.

Candidate outputs and rebuilt metrics go to `outputs/reid_split_validation/`.
The CSV and identity-check metadata are copied to `outputs/reid_split/gt/` only
after the candidate directory matches the recorded checksum. Tracked reference
reports, configuration, and `dvc.lock` are preserved.

This is a partial extraction of the raw dataset. Do not use `dvc add data/raw`
or `dvc commit raw_data.dvc` to replace the team's complete raw-data version.

## Validate the CSV and image paths

```bash
.venv/bin/python -m src.reid.check_shared_split \
  --archive ../multi-camera-vehicle-re-identification-in-roundabouts/data/RoundaboutHD.zip
```

The checker verifies the exact split checksum, schema, integer fields, counts,
identity and group separation, roles, time windows, and cross-camera gallery
matches for every query. It checks every CSV image path against both the archive
index and extracted files, including filename camera/ID and the 0-based to
1-based frame conversion. It reads eight training-image headers to check sizes.
It does not run inference or measure ReID accuracy.

Expected counts from the tracked reference report:

| Split | Identities | Rows | Queries | Gallery |
|---|---:|---:|---:|---:|
| Train | 225 | 27,798 | — | — |
| Validation | 40 | 4,975 | 80 | 4,895 |
| Test | 76 | 10,038 | 164 | 9,874 |
| Excluded | — | 22,061 | — | — |
| Total | — | 64,872 | — | — |

The excluded rows can include identities that have usable images in another
window; they must never be treated as an additional training set.

Local reports (excluded from Git):

- `outputs/reid_split_validation/rebuild.json`: archive source, exact checksum,
  elapsed time, and peak process memory.
- `outputs/reid_split_validation/validation.json`: actual counts and each check's result.

Stop after the data checks. Training and model evaluation are separate steps.
