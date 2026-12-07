#!/usr/bin/env python3
"""Download Smart Sort's private prepared Kaggle dataset into a local folder.

Requires Kaggle CLI authentication and access to haydengamble/smartsort-prepared.
The output preserves train/<class>, val/<class>, test/<class>, and
source_manifest.json. A source_index.csv lets users filter samples by source
without rearranging the class-folder layout expected by training.

Example:
    python ml/scripts/data/download_kaggle_prepared.py
    python ml/scripts/data/download_kaggle_prepared.py --destination E:/SmartSort/prepared
"""
import argparse
import csv
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import stat
import subprocess
import tempfile
import zipfile


DATASET = "haydengamble/smartsort-prepared"
ML_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DESTINATION = ML_ROOT / "data" / "kaggle_prepared"
REQUIRED_SPLITS = ("train", "val", "test")


def safe_extract(archive_path, destination):
    """Extract a Kaggle ZIP while rejecting path traversal and symlinks."""
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            posix_name = PurePosixPath(member.filename.replace("\\", "/"))
            windows_name = PureWindowsPath(member.filename)
            if (posix_name.is_absolute() or windows_name.is_absolute()
                    or windows_name.drive or ".." in posix_name.parts):
                raise ValueError(f"Unsafe path in dataset archive: {member.filename}")
            target = (destination / Path(*posix_name.parts)).resolve()
            if target != destination and destination not in target.parents:
                raise ValueError(f"Unsafe path in dataset archive: {member.filename}")
            mode = member.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ValueError(f"Dataset archive contains a symlink: {member.filename}")
        archive.extractall(destination)


def find_prepared_root(root):
    """Locate the unique extracted prepared dataset directory."""
    matches = []
    for manifest in Path(root).rglob("source_manifest.json"):
        parent = manifest.parent
        if all((parent / split).is_dir() for split in REQUIRED_SPLITS):
            matches.append(parent)
    if len(matches) != 1:
        raise ValueError(
            "Expected one folder containing train/, val/, test/, and "
            f"source_manifest.json; found {len(matches)} under {root}."
        )
    return matches[0]


def write_source_index(data_root):
    """Write a compact source-to-image index without duplicating or moving images."""
    data_root = Path(data_root)
    manifest_path = data_root / "source_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    records = manifest.get("records")
    if not isinstance(records, list):
        raise ValueError(f"Manifest has no records list: {manifest_path}")

    fields = ("source", "split", "label", "file", "origin", "annotation", "sha256")
    index_path = data_root / "source_index.csv"
    rows = []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Manifest contains a non-object record.")
        row = {field: str(record.get(field, "")) for field in fields}
        if row["split"] not in REQUIRED_SPLITS or not row["label"] or not row["file"]:
            raise ValueError(f"Invalid source-manifest record: {record}")
        image_path = data_root / row["split"] / row["label"] / row["file"]
        if not image_path.is_file():
            raise FileNotFoundError(f"Manifest image is missing: {image_path}")
        rows.append(row)

    rows.sort(key=lambda row: (row["source"], row["split"], row["label"], row["file"]))
    with index_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def validate_prepared_root(data_root):
    data_root = Path(data_root)
    manifest_path = data_root / "source_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Prepared dataset is missing {manifest_path}")
    for split in REQUIRED_SPLITS:
        if not (data_root / split).is_dir():
            raise FileNotFoundError(f"Prepared dataset is missing {split}/")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    classes = manifest.get("classes")
    if not isinstance(classes, list) or "aluminum_can" not in classes:
        raise ValueError("Dataset manifest does not declare the aluminum_can class.")
    return manifest


def download(args):
    destination = Path(args.destination).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(
            f"Destination already exists; choose an empty new path to avoid "
            f"overwriting data: {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
            prefix=".smartsort_kaggle_download_", dir=destination.parent) as temporary:
        temporary = Path(temporary)
        download_dir = temporary / "download"
        download_dir.mkdir()
        subprocess.run(
            ["kaggle", "datasets", "download", "-d", DATASET,
             "-p", str(download_dir), "--force"],
            check=True,
        )
        archives = sorted(download_dir.glob("*.zip"))
        if len(archives) != 1:
            raise FileNotFoundError(
                f"Expected one Kaggle dataset ZIP in {download_dir}; found {len(archives)}."
            )

        outer_dir = temporary / "outer"
        safe_extract(archives[0], outer_dir)
        bundles = sorted(outer_dir.rglob("smartsort_bundle.zip"))
        if bundles:
            if len(bundles) != 1:
                raise ValueError(f"Expected one smartsort_bundle.zip; found {len(bundles)}.")
            extracted = temporary / "prepared"
            safe_extract(bundles[0], extracted)
            prepared_root = find_prepared_root(extracted)
        else:
            prepared_root = find_prepared_root(outer_dir)

        staged = temporary / "publish"
        shutil.move(str(prepared_root), str(staged))
        validate_prepared_root(staged)
        image_count = write_source_index(staged)
        os.replace(staged, destination)

    print(f"Downloaded {DATASET} to {destination}")
    print(f"Verified train/val/test, source manifest, aluminum_can, and {image_count} indexed images.")
    print(f"Source index: {destination / 'source_index.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION,
                        help="New output folder (default: ml/data/kaggle_prepared)")
    download(parser.parse_args())


if __name__ == "__main__":
    main()
