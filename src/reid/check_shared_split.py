"""Validate the shared CSV against its locked version and the local crop archive."""
import argparse
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image
import yaml

from src.common.config import ROOT, load_params
from src.data.reid_split import COLUMNS
from src.reid.rebuild_shared_split import hash_folder

OUT = ROOT / "outputs/reid_split_validation"
CSV = ROOT / "outputs/reid_split/gt/crops.csv"
PATH = re.compile(r"data/raw/RoundaboutHD/RoundaboutHD_Reid_subset/(train_images|query_images|test_images)/(\d+)_(cam0[1-4])_(\d+)\.jpg")


def validate(archive: Path) -> dict:
    df = pd.read_csv(CSV)
    if list(df.columns) != COLUMNS:
        raise ValueError(f"Unexpected CSV columns: {list(df.columns)}")
    expected = json.loads((ROOT / "reports/metrics/reid_split_gt.json").read_text())
    windows = load_params()["det_split"]["windows"]
    lock = yaml.safe_load((ROOT / "dvc.lock").read_text())
    digest = next(o["md5"] for o in lock["stages"]["reid_split"]["outs"]
                  if o["path"] == "outputs/reid_split/gt")
    checks = {
        "matches_locked_dvc_checksum": hash_folder(CSV.parent) == digest,
        "row_count_matches": len(df) == expected["unique_crops"],
        "no_missing_values": not df.isna().any().any(),
        "unique_paths": bool(df.path.is_unique),
        "valid_splits": bool(df.split.isin(["train", "val", "test", "excluded"]).all()),
        "positive_crop_dimensions": bool(((df.w > 0) & (df.h > 0)).all()),
        "frames_in_range": bool(df.frame.between(1, 9000).all()),
    }
    numeric = df[["frame", "track_id", "global_id", "vehicle_id", "group", "file_id", "w", "h"]].to_numpy()
    checks["integer_numeric_fields"] = bool(np.isfinite(numeric).all() and (numeric % 1 == 0).all())
    kept = df[df.split != "excluded"]
    checks["vehicle_ids_disjoint"] = bool((kept.groupby("vehicle_id").split.nunique() == 1).all())
    checks["identity_groups_disjoint"] = bool((kept.groupby("group").split.nunique() == 1).all())
    rows = []
    for split in ["train", "val", "test", "excluded"]:
        part = df[df.split == split]
        roles = {"train": ["train"], "val": ["query", "gallery"],
                 "test": ["query", "gallery"], "excluded": ["excluded"]}[split]
        checks[f"{split}_roles"] = bool(part.role.isin(roles).all())
        summary = {"split": split, "rows": len(part), "identities": int(part.vehicle_id.nunique()),
                   "queries": int(part.role.eq("query").sum()), "gallery": int(part.role.eq("gallery").sum())}
        checks[f"{split}_row_count"] = len(part) == expected[f"{split}_crops"]
        if split != "excluded":
            checks[f"{split}_identity_count"] = summary["identities"] == expected[f"{split}_ids"]
        if split in ["val", "test"]:
            checks[f"{split}_query_count"] = summary["queries"] == expected[f"{split}_query"]
            checks[f"{split}_gallery_count"] = summary["gallery"] == expected[f"{split}_gallery"]
            checks[f"{split}_window"] = bool(part.frame.between(*windows[split]).all())
            gallery = part[part.role == "gallery"].groupby("vehicle_id").cam.agg(set)
            checks[f"{split}_queries_have_cross_camera_match"] = all(
                gallery.get(r.vehicle_id, set()) - {r.cam} for r in part[part.role == "query"].itertuples())
        rows.append(summary)
    train = df[df.split == "train"]
    checks["train_crops_outside_eval_windows"] = not any(
        train.frame.between(*windows[s]).any() for s in ["val", "test"])

    missing_zip, missing_local, wrong_names = [], [], []
    with ZipFile(archive) as z:
        names = set(z.namelist())
        for r in df.itertuples():
            match = PATH.fullmatch(r.path)
            if not match or (int(match[2]), match[3], int(match[4]) + 1) != (r.file_id, r.cam, r.frame):
                wrong_names.append(r.path)
                continue
            if r.path.removeprefix("data/raw/") not in names:
                missing_zip.append(r.path)
            if not (ROOT / r.path).is_file():
                missing_local.append(r.path)
    checks["filename_camera_id_and_frame_agree"] = not wrong_names
    checks["all_paths_in_archive"] = not missing_zip
    checks["all_paths_available_locally"] = not missing_local
    # Read only eight image headers, spread across training cameras.
    sample = train.groupby("cam", sort=True).head(2)
    sizes_ok = True
    for r in sample.itertuples():
        if not (ROOT / r.path).is_file():
            sizes_ok = False
            continue
        with Image.open(ROOT / r.path) as im:
            sizes_ok &= im.size == (r.w, r.h)
    checks["sample_image_dimensions_match"] = bool(sizes_ok)
    return {"passed": all(checks.values()), "csv": str(CSV.relative_to(ROOT)),
            "split_dvc_md5": digest, "rows": len(df), "columns": list(df.columns),
            "splits": rows, "checks": checks, "image_headers_checked": len(sample),
            "missing_archive_paths": missing_zip[:10], "missing_local_paths": missing_local[:10],
            "invalid_names": wrong_names[:10], "training": False,
            "scope": "CSV checks, archive path checks and eight image headers; no model evaluation."}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", required=True, type=Path)
    report = validate(ap.parse_args().archive)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(pd.DataFrame(report["splits"]).to_string(index=False))
    print(f"Checks passed: {sum(report['checks'].values())}/{len(report['checks'])}")
    if not report["passed"]:
        raise SystemExit("Failed: " + ", ".join(k for k, v in report["checks"].items() if not v))
    print(f"Report: {OUT / 'validation.json'}")
