"""Package the current OSNet code and train/val images without running a model."""
import csv
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/interim/osnet_colab/osnet_colab_bundle.zip"
CODE = [
    "params.yaml", "requirements-osnet-colab.txt",
    "src/__init__.py", "src/common/__init__.py", "src/common/config.py",
    "src/reid/__init__.py", "src/reid/base.py", "src/reid/osnet.py",
    "src/reid/osnet_train.py", "src/reid/osnet_eval.py",
    "src/reid/osnet_training_data.py", "src/reid/smoke_osnet.py",
    "src/evaluation/__init__.py", "src/evaluation/reid_eval.py",
    "third_party/deep_person_reid/osnet.py",
    "third_party/deep_person_reid/LICENSE", "third_party/deep_person_reid/README.md",
    "models/reid/osnet_smoke/osnet_x0_25_imagenet.pth",
    "outputs/reid_split/gt/crops.csv",
]


def main():
    if OUT.exists():
        raise SystemExit(f"Bundle already exists; move it before rebuilding: {OUT}")
    with (ROOT / "outputs/reid_split/gt/crops.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    images = sorted({r["path"] for r in rows if r["split"] in {"train", "val"}})
    paths = CODE + images
    for name in paths:
        path = ROOT / name
        if not path.resolve().is_relative_to(ROOT) or not path.is_file():
            raise ValueError(f"Missing or invalid bundle path: {name}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUT.with_suffix(".partial")
    manifest = {"purpose": "osnet_train_val", "image_count": len(images),
                "split_rows": {s: sum(r["split"] == s for r in rows) for s in ("train", "val")},
                "test_images_included": False, "files": {}}
    try:
        # JPEGs are already compressed. Stored ZIP avoids sustained compression load.
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED) as archive:
            for i, name in enumerate(paths):
                data = (ROOT / name).read_bytes()
                archive.writestr(name, data)
                manifest["files"][name] = hashlib.sha256(data).hexdigest()
                if (i + 1) % 5000 == 0:
                    print(f"Packed {i + 1}/{len(paths)} files", flush=True)
            archive.writestr("bundle_manifest.json", json.dumps(manifest, indent=2) + "\n")
        temporary.rename(OUT)
    finally:
        temporary.unlink(missing_ok=True)
    checksum = hashlib.sha256()
    with OUT.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            checksum.update(chunk)
    receipt = {"bundle": str(OUT), "bytes": OUT.stat().st_size,
               "sha256": checksum.hexdigest(), "image_count": len(images),
               "split_rows": manifest["split_rows"]}
    OUT.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
