"""Extract exactly four real crops from an existing RoundaboutHD ZIP.

This creates an inspection manifest, NOT the team's corrected ReID split.
Only ZIP metadata and four small JPEGs are read; videos stay in the archive.
"""
import argparse
import csv
import io
import json
from pathlib import Path
import re
from zipfile import ZipFile

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/interim/osnet_smoke"
NAME = re.compile(r"RoundaboutHD/RoundaboutHD_Reid_subset/train_images/(\d+)_cam(\d{2})_(\d+)\.jpg")


def prepare(archive: Path) -> Path:
    with ZipFile(archive) as z:
        candidates = {}
        for name in sorted(z.namelist()):
            m = NAME.fullmatch(name)
            if not m:
                continue
            file_id, camera, frame0 = map(int, m.groups())
            # Inspect only the training TIME WINDOW. This does not assign a split:
            # a vehicle in that window can still be excluded from the team's train.
            if 1801 <= frame0 + 1 <= 6750:
                candidates.setdefault(file_id, {}).setdefault(camera, name)
        selected = []
        for _, cameras in sorted(candidates.items()):
            if len(cameras) >= 2:
                selected.extend(cameras[c] for c in sorted(cameras)[:2])
            if len(selected) == 4:
                break
        if len(selected) != 4:
            raise ValueError("Archive lacks four suitable crops from two file IDs / two cameras each.")

        # Decode and check all four before writing anything.
        images = []
        for name in selected:
            info = z.getinfo(name)
            if info.file_size > 10_000_000:
                raise ValueError(f"Unexpectedly large crop: {name}")
            data = z.read(name)
            with Image.open(io.BytesIO(data)) as img:
                img.load()
                images.append((name, data, img.size, info.CRC))

    (OUT / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for name, data, (w, h), crc in images:
        file_id, cam, frame0 = map(int, NAME.fullmatch(name).groups())
        dest = OUT / "images" / Path(name).name
        dest.write_bytes(data)
        rows.append(dict(path=dest.relative_to(ROOT).as_posix(), file_id=file_id,
                         cam=f"cam{cam:02d}", frame=frame0 + 1, w=w, h=h,
                         purpose="smoke_only", archive_member=name, crc32=f"{crc:08x}"))
    manifest = OUT / "samples.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "source.json").write_text(json.dumps({
        "archive": str(archive.resolve()), "images": len(rows),
        "note": "file_id is the original filename ID, not corrected vehicle_id. No train/val/test split or identity claims."
    }, indent=2) + "\n")
    print(f"Extracted only {len(rows)} JPEGs ({sum(len(x[1]) for x in images):,} bytes).")
    print(manifest)
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", required=True, type=Path)
    prepare(ap.parse_args().archive)
