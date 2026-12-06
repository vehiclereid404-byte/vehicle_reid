# First OSNet run in Google Colab

Open `notebooks/5.0-ms-osnet-colab.ipynb`. All notebook text is in English.
The notebook uses the current local OSNet implementation and shared scorer;
it does not depend on these uncommitted changes being available on GitHub.

## Prepare and upload

The local bundle is built without loading or training the model:

```bash
.venv/bin/python -m src.reid.package_colab
```

This writes `data/interim/osnet_colab/osnet_colab_bundle.zip` and a JSON receipt
with the archive checksum. Existing bundles are never overwritten. After code
changes, move the previous bundle and rebuild it before a new cloud experiment.
The ZIP includes an explicit list of required code files, the official ImageNet
checkpoint, the unmodified shared CSV, and only train/validation crop images.
No videos, test images, credentials, Git metadata or local environment are bundled.
JPEGs are stored without recompression to keep local preparation lightweight.

Create `vehicle_reid_colab` in your Google Drive and upload the ZIP into it.
Upload the ZIP itself, not thousands of individual images. Keep this folder private.

## Open and connect

In VS Code, install Google's official Colab extension if needed, open the notebook,
and select a Colab GPU kernel. Sign in through Google's UI. Use the Command Palette
command `Colab: Mount Google Drive to Server...` to mount Drive. The notebook
expects `/content/drive/MyDrive`; adjust `DRIVE_ROOT` if your mount differs.

Alternatively, upload the notebook at https://colab.research.google.com/ and
select a GPU under Runtime > Change runtime type. Its Drive cell can mount
Drive in the browser UI. Official extension instructions:
https://github.com/googlecolab/colab-vscode

## Run cells in order

1. Verify the runtime is Linux with `/content` and an available CUDA GPU.
2. Connect Drive, extract the archive to a fresh Colab-local directory and
   verify every file against the embedded SHA-256 manifest.
3. Install `requirements-osnet-colab.txt`, preserving Colab's preinstalled
   CUDA-enabled PyTorch. Do not install the Mac-specific requirements pins.
4. Validate split separation and every train/validation path; check inference
   on four training crops. This is not a recognition-quality evaluation.
5. Run the training cell: one epoch, 8 identities x 4 crops, using CUDA.
6. Inspect the history and completion report. This is a first validation result;
   final test evaluation and cross-camera matching remain separate work.

Each run gets a unique name. In Drive, `vehicle_reid_colab/runs/<run>/` contains
the checkpoint and training outputs, `logs/` contains logs, dependency versions
and the input manifest, and `mlruns/` contains local MLflow experiment records.
The notebook links the trainer's output directories to Drive before starting.
Images are read from Colab's local disk. The original source checkpoint is preserved.

Colab resources and runtime duration are not guaranteed:
https://research.google.com/colaboratory/faq.html
Checkpoint/history writes happen after an epoch; interrupting the first epoch
can leave no trained checkpoint. Stopping the cell terminates its subprocess.
Optimizer/scheduler resume is not implemented. A subsequent run starts from the
original ImageNet checkpoint, so repeating one epoch does not accumulate training.

## Verification scope

Local checks can validate notebook Python syntax, archive contents/checksums,
data paths, imports and the existing trainer tests. A successful CUDA run can
only be confirmed after connecting to an actual Colab GPU runtime. Preparing
this notebook does not start training or upload files automatically.
