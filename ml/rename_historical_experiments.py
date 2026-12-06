#!/usr/bin/env python3
"""Safely rename historical Smart Sort experiment labels without rewriting Git history.

Dry-run is the default. Run from the repository root:
    python ml/rename_historical_experiments.py --root .
    python ml/rename_historical_experiments.py --root . --apply

Only explicitly listed directories/tokens are changed. Raw image archives, model
weights, source images, and .git history are never touched.
"""
from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

DIRECTORY_RENAMES = (
    (Path("ml/day1_focused_9class"), Path("ml/focused_9class_candidate")),
    (Path("ml/day1_original_9class"), Path("ml/original_9class_baseline")),
    (Path("ml/cloud/day1_kernel_20261129"), Path("ml/cloud/kaggle_kernel_archive_20261129")),
    (Path("ml/cloud/day1_upload_20261129"), Path("ml/cloud/kaggle_dataset_archive_20261129")),
)
TEXT_RENAMES = {
    "day1_focused_9class": "focused_9class_candidate",
    "day1_original_9class": "original_9class_baseline",
    "day1_kernel_20261129": "kaggle_kernel_archive_20261129",
    "day1_upload_20261129": "kaggle_dataset_archive_20261129",
    "smartsort-day1-focus-20261129": "smartsort-initial-model-source-20261129",
}
TEXT_SUFFIXES = {
    ".py", ".json", ".yml", ".yaml", ".md", ".txt", ".csv", ".html", ".toml", ".ini"
}
SKIP_DIRS = {".git", ".pytest_cache", "__pycache__", "raw_data", ".venv", "venv"}


def iter_text_files(root: Path):
    roots = [root / "ml", root / ".github" / "workflows"]
    for scan_root in roots:
        if not scan_root.is_dir():
            continue
        for current, dirs, files in os.walk(scan_root):
            dirs[:] = [name for name in dirs if name not in SKIP_DIRS]
            for name in files:
                path = Path(current) / name
                if path.suffix.lower() in TEXT_SUFFIXES and path.is_file():
                    yield path


def atomic_write(path: Path, payload: bytes):
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."), help="Repository root")
    parser.add_argument("--apply", action="store_true", help="Apply the displayed renames (default is dry-run)")
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_dir():
        parser.error(f"Repository root does not exist: {root}")

    folder_actions = []
    for old_rel, new_rel in DIRECTORY_RENAMES:
        old, new = root / old_rel, root / new_rel
        if old.exists() and new.exists():
            parser.error(f"Refusing to overwrite existing destination: {new}")
        if old.exists():
            folder_actions.append((old, new))

    replacements = []
    for path in iter_text_files(root):
        try:
            original = path.read_bytes()
            decoded = original.decode("utf-8-sig")
        except (OSError, UnicodeDecodeError):
            continue
        updated = decoded
        for old, new in TEXT_RENAMES.items():
            updated = updated.replace(old, new)
        if updated != decoded:
            replacements.append((path, updated.encode("utf-8")))

    print("Repository:", root)
    print("Directory renames:")
    for old, new in folder_actions:
        print(f"  {old.relative_to(root)} -> {new.relative_to(root)}")
    print(f"Text files with reference updates: {len(replacements)}")
    for path, _payload in replacements:
        print("  ", path.relative_to(root))
    if not args.apply:
        print("DRY RUN ONLY. Add --apply to perform these changes. Git history and raw_data are untouched.")
        return

    # Rename first; references in the moved folders were already gathered by path
    # and are still valid after their parent directory moves, so remap descendants.
    moved_pairs = []
    for old, new in folder_actions:
        new.parent.mkdir(parents=True, exist_ok=True)
        os.replace(old, new)
        moved_pairs.append((old, new))
    for old_path, payload in replacements:
        path = old_path
        for old_dir, new_dir in moved_pairs:
            try:
                path = new_dir / old_path.relative_to(old_dir)
                break
            except ValueError:
                pass
        if path.exists():
            atomic_write(path, payload)
    print("Applied the approved historical naming updates. No folder contents or Git commits were deleted.")


if __name__ == "__main__":
    main()
