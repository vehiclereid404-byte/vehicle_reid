# OSNet source

`osnet.py` is copied without modifications from the official Torchreid repository:

- Repository: https://github.com/KaiyangZhou/deep-person-reid
- Commit: `f8cd150fdf77e8d9e1ed143b7f308c2c609ded50`
- File: `torchreid/models/osnet.py`
- License: MIT, included in `LICENSE`.

Only the model definition is vendored so the small local check does not need
Torchreid's training, dataset and visualization dependencies. Our adapter loads
the checkpoint explicitly with `weights_only=True`; it does not call the upstream
automatic download function. Model computation is unchanged.
