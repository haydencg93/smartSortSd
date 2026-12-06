#!/usr/bin/env python3
"""Verified, non-destructive backup of local Smart Sort datasets and benchmarks.

Copies the listed source data, manifests, historical Kaggle bundles, and
benchmark assets to a user-selected drive. It never deletes or moves originals.

Example:
    python ml/backup_ml_datasets.py --destination E:/SmartSortBackup
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from datetime import datetime


REPO_ROOT = Path(__file__).resolve().parents[1]
BACKUP_PATHS = (
    "ml/raw_data",
    "ml/data",
    "ml/data_6class",
    "ml/aluminum_can_source",
    "ml/can_review",
    "ml/incoming_realwaste",
    "ml/realwaste.zip",
    "ml/tests/heldout_neoavara",
    "ml/tests/SmartSort_100_Image_Benchmark",
    "ml/cloud/SmartSort_450_Image_Benchmark",
    "ml/tests/SmartSort_450_Image_Benchmark",
    "ml/tests/smartsort_450_results",
    "ml/cloud/benchmark_upload_20261130",
    "ml/cloud/benchmark_kernel_20261130",
    "ml/cloud/kaggle_dataset_archive_20261129",
    "ml/cloud/kaggle_kernel_archive_20261129",
    "kaggle_upload",
    "kaggle_upload_v2",
    "kaggle_upload_aluminum_v1",
)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inventory_sources(repo_root=REPO_ROOT):
    """Return existing in-scope files and missing source paths, without copying."""
    repo_root = Path(repo_root).resolve()
    files = []
    missing = []
    for relative in BACKUP_PATHS:
        source = repo_root / relative
        if not source.exists():
            missing.append(relative)
            continue
        if source.is_symlink():
            raise ValueError(f"Refusing to follow dataset symlink: {source}")
        if source.is_file():
            files.append((relative, source))
            continue
        for path in sorted(source.rglob("*")):
            if path.is_symlink():
                raise ValueError(f"Refusing to follow dataset symlink: {path}")
            if path.is_file():
                files.append((relative, path))
    return files, missing


def copy_verified(files, repo_root, backup_root):
    """Copy files preserving their repository paths and verify each SHA-256."""
    manifest_files = []
    for source_group, source in files:
        relative = source.relative_to(repo_root)
        target = backup_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        source_hash = sha256_file(source)
        copied_hash = sha256_file(target)
        if source_hash != copied_hash:
            raise IOError(f"Backup verification failed for {source}")
        manifest_files.append({
            "source": relative.as_posix(),
            "backup": target.relative_to(backup_root).as_posix(),
            "size_bytes": source.stat().st_size,
            "sha256": source_hash,
            "source_group": source_group,
        })
    return manifest_files


def backup(args):
    repo_root = Path(args.repo_root).expanduser().resolve()
    destination = Path(args.destination).expanduser().resolve()
    if destination == repo_root or repo_root in destination.parents:
        raise ValueError("Backup destination must be outside the repository.")
    if destination in repo_root.parents:
        raise ValueError("Do not use a drive root that contains the repository as the backup destination.")
    if (destination.drive and repo_root.drive
            and destination.drive.casefold() == repo_root.drive.casefold()):
        raise ValueError("Choose a backup destination on a different drive from the repository.")
    drive_root = Path(destination.anchor)
    if not drive_root.exists():
        raise FileNotFoundError(f"Destination drive is not mounted: {drive_root}")
    destination.mkdir(parents=True, exist_ok=True)
    if not destination.is_dir():
        raise NotADirectoryError(f"Backup destination is not a directory: {destination}")

    files, missing = inventory_sources(repo_root)
    if not files:
        raise FileNotFoundError("No dataset or benchmark files were found to back up.")
    required_bytes = sum(path.stat().st_size for _, path in files)
    free_bytes = shutil.disk_usage(destination).free
    if required_bytes > free_bytes:
        raise OSError(
            f"Insufficient free space on {destination}: "
            f"need {required_bytes / (1024**3):.2f} GiB, "
            f"have {free_bytes / (1024**3):.2f} GiB."
        )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_root = destination / f"SmartSort_ML_Backup_{timestamp}"
    backup_root.mkdir()
    manifest_files = copy_verified(files, repo_root, backup_root)
    manifest = {
        "created_at": datetime.now().astimezone().isoformat(),
        "repository": str(repo_root),
        "file_count": len(manifest_files),
        "total_bytes": required_bytes,
        "missing_source_paths": missing,
        "files": manifest_files,
    }
    manifest_path = backup_root / "backup_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Verified backup: {backup_root}")
    print(f"Files copied: {len(manifest_files)}")
    print(f"Data copied: {required_bytes / (1024**3):.2f} GiB")
    print(f"Missing optional paths: {missing}")
    print(f"Manifest: {manifest_path}")
    print("Original files were not moved or deleted.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", required=True, type=Path,
                        help="Mounted external drive/folder, e.g. E:/SmartSortBackup")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    backup(parser.parse_args())


if __name__ == "__main__":
    main()
