"""Reproduce the locked ReID split from a local ZIP; no videos, models or training.

Uses the existing data-stage functions unchanged. Accepts the result only when
its DVC directory checksum matches dvc.lock. Writes diagnostic output separately
so tracked reference reports are not overwritten.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import resource
import shutil
import sys
import time
from zipfile import ZipFile

import pandas as pd
import yaml

from src.common.config import ROOT, load_params
from src.common.io import GLOBAL_COLS, TRACK_COLS, write_table
from src.data import prepare, reid_split
from src.data.boxes import clip_to_xywh

CHECK_DIR = ROOT / "outputs/reid_split_validation"


def md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def directory_hash(entries: list[dict]) -> str:
    entries = sorted(entries, key=lambda x: x["relpath"])
    return md5(json.dumps(entries, sort_keys=True).encode()) + ".dir"


def hash_folder(folder: Path) -> str:
    return directory_hash([{"relpath": p.relative_to(folder).as_posix(), "md5": md5(p.read_bytes())}
                           for p in sorted(folder.rglob("*")) if p.is_file()])


def verify_folder(folder: Path, expected: str) -> None:
    actual = hash_folder(folder)
    if actual != expected:
        raise ValueError(f"Checksum mismatch: {folder}: {actual}, expected {expected}")
    print(f"Verified DVC checksum: {folder.relative_to(ROOT)} = {actual}", flush=True)


def verify_gt_folder(folder: Path, expected: str) -> None:
    # prepare.write_table uses the OS default newline. The locked GT tables were
    # written on Windows. Change only line endings, and only if that proves an
    # exact match to the recorded content; never mask a difference in values.
    if hash_folder(folder) != expected:
        files = sorted(p for p in folder.rglob("*") if p.is_file())
        windows = {p: p.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n") for p in files}
        digest = directory_hash([{"relpath": p.relative_to(folder).as_posix(), "md5": md5(b)}
                                 for p, b in windows.items()])
        if digest == expected:
            for p, b in windows.items():
                p.write_bytes(b)
    verify_folder(folder, expected)


def extract_inputs(archive: Path, lock: dict):
    deps = {d["path"]: d for d in lock["stages"]["reid_split"]["deps"]}
    raw = ROOT / "data/raw"
    crop_prefix = "RoundaboutHD/RoundaboutHD_Reid_subset/"
    required = {"RoundaboutHD/Multi_CAM_Ground_Turth.txt", "RoundaboutHD/Vehicle_statistic.xlsx"}
    required |= {f"RoundaboutHD/imagesc00{c}/SCT/SCT_GT.txt" for c in range(1, 5)}
    entries = []
    with ZipFile(archive) as z:
        chosen = [i for i in z.infolist() if i.filename in required or
                  (i.filename.startswith(crop_prefix) and i.filename.endswith(".jpg"))]
        crop_count = sum(i.filename.startswith(crop_prefix) for i in chosen)
        expected = deps["data/raw/RoundaboutHD/RoundaboutHD_Reid_subset"]
        if crop_count != expected["nfiles"] or not required.issubset({i.filename for i in chosen}):
            raise ValueError("Archive does not contain all recorded crops and annotations.")
        for n, info in enumerate(chosen, 1):
            rel = PurePosixPath(info.filename)
            if rel.is_absolute() or ".." in rel.parts or info.file_size > 20_000_000:
                raise ValueError(f"Unexpected archive entry: {info.filename}")
            data = z.read(info)
            dest = raw / rel
            if dest.exists():
                if md5(dest.read_bytes()) != md5(data):
                    raise ValueError(f"Existing input differs; refusing to overwrite: {dest}")
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
            if info.filename.startswith(crop_prefix):
                entries.append({"relpath": info.filename[len(crop_prefix):], "md5": md5(data)})
            if n % 10000 == 0:
                print(f"Extracted/verified {n:,} input files", flush=True)
    if directory_hash(entries) != expected["md5"]:
        raise ValueError("Crop archive content does not match the locked DVC input.")
    # Verify the remaining small inputs against their original prepare-stage hashes.
    for dep in lock["stages"]["prepare"]["deps"]:
        if dep["path"].removeprefix("data/raw/") in required:
            if md5((ROOT / dep["path"]).read_bytes()) != dep["md5"]:
                raise ValueError(f"Annotation checksum mismatch: {dep['path']}")
    stats = deps["data/raw/RoundaboutHD/Vehicle_statistic.xlsx"]
    if md5((ROOT / stats["path"]).read_bytes()) != stats["md5"]:
        raise ValueError("Vehicle statistics checksum mismatch")
    print(f"Verified all {crop_count:,} crops and six annotation files. No videos extracted.", flush=True)


def build_gt(params: dict, expected: dict):
    paths = [ROOT / p for p in expected]
    if any(p.exists() and any(p.iterdir()) for p in paths):
        for path, digest in expected.items():
            verify_gt_folder(ROOT / path, digest)
        return
    raw = ROOT / params["raw_dir"]
    p = params["prepare"]
    mc, _ = prepare.correct_multicam(prepare.read_multicam(raw / "Multi_CAM_Ground_Turth.txt"),
                                    p.get("mc_corrections"))
    globals_ = []
    for cam in params["cameras"]:
        sct = prepare.read_sct(prepare.cam_dir(raw, cam) / "SCT/SCT_GT.txt")
        sct, _ = prepare.attach_mc_ids(sct, mc[mc.cam == cam].reset_index(drop=True), p["match_iou"])
        sct, _ = prepare.split_id_switches(sct)
        sct, _, _ = prepare.split_lost_ids(sct)
        sct, _ = prepare.drop_duplicates(sct)
        tracks = clip_to_xywh(sct, p["frame_width"], p["frame_height"])
        tracks["score"], tracks["cls"] = 1.0, 2
        tracks = tracks.sort_values(["frame", "track_id"], kind="stable")
        write_table(tracks, ROOT / f"outputs/tracks/gt/{cam}.csv", TRACK_COLS)
        glob, _ = prepare.global_ids(sct, cam, p["single_cam_id_offset"])
        globals_.append(glob)
        print(f"Prepared GT for {cam}: {tracks.track_id.nunique()} tracks", flush=True)
    write_table(pd.concat(globals_, ignore_index=True), ROOT / "outputs/matching/gt/global_ids.csv", GLOBAL_COLS)
    for path, digest in expected.items():
        verify_gt_folder(ROOT / path, digest)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, required=True)
    args = ap.parse_args()
    start = time.perf_counter()
    lock = yaml.safe_load((ROOT / "dvc.lock").read_text())
    stage = lock["stages"]["reid_split"]
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    extract_inputs(args.archive, lock)
    expected_gt = {d["path"]: d["md5"] for d in stage["deps"] if d["path"].startswith("outputs/")}
    build_gt(load_params(), expected_gt)
    destination = ROOT / "outputs/reid_split/gt"
    expected_split = next(o["md5"] for o in stage["outs"] if o["path"] == "outputs/reid_split/gt")
    if destination.exists() and any(destination.iterdir()):
        verify_folder(destination, expected_split)
    else:
        # Keep candidates and metrics away from the authoritative output until verified.
        reid_split.OUT_DIR = CHECK_DIR / "candidate"
        reid_split.METRICS = CHECK_DIR / "rebuilt_metrics.json"
        print("Running the existing ReID split code (data processing only)...", flush=True)
        reid_split.main()
        verify_folder(reid_split.OUT_DIR, expected_split)
        destination.mkdir(parents=True, exist_ok=True)
        for name in ["crops.csv", "checks.json"]:
            shutil.copyfile(reid_split.OUT_DIR / name, destination / name)
    verify_folder(destination, expected_split)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report = {"source": str(args.archive.resolve()), "split_dvc_md5": expected_split,
              "matches_recorded_split": True, "elapsed_seconds": round(time.perf_counter() - start, 2),
              "process_peak_memory_mib": round(peak / (1024**2 if sys.platform == "darwin" else 1024), 1),
              "training": False, "videos_extracted": False}
    (CHECK_DIR / "rebuild.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
