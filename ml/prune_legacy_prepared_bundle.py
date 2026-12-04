#!/usr/bin/env python3
"""Create a cleaned copy of a legacy prepared bundle with an obsolete class removed.

The input ZIP is never modified. The old checkpoint and its class sidecar are
excluded together because changing class metadata without changing checkpoint
weights would corrupt the classifier-row mapping. The original ZIP remains a
rollback/archive copy until the new model has been trained and accepted.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import tempfile
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

REMOVED_LEGACY_LABEL = "light_bulb"
SPLITS = {"train", "val", "valid", "validation", "test"}


def _is_removed_image(path: PurePosixPath) -> bool:
    parts = path.parts
    return any(
        part.lower() in SPLITS
        and index + 1 < len(parts)
        and parts[index + 1] == REMOVED_LEGACY_LABEL
        for index, part in enumerate(parts[:-1])
    )


def _clean_manifest(data: dict) -> tuple[dict, int]:
    rows = data.get("records")
    if not isinstance(rows, list):
        raise ValueError("source_manifest.json must contain a records list")
    removed_records = sum(
        1 for row in rows
        if isinstance(row, dict) and row.get("label") == REMOVED_LEGACY_LABEL
    )
    kept_rows = [
        row for row in rows
        if not isinstance(row, dict) or row.get("label") != REMOVED_LEGACY_LABEL
    ]
    data["records"] = kept_rows

    classes = [
        label for label in data.get("classes", [])
        if label != REMOVED_LEGACY_LABEL
    ]
    data["classes"] = classes
    data["class_to_idx"] = {label: index for index, label in enumerate(classes)}

    counts = Counter(row.get("label") for row in kept_rows if isinstance(row, dict))
    data["counts"] = {label: int(counts[label]) for label in classes if counts[label]}

    split_counts: dict[str, Counter] = {}
    for row in kept_rows:
        if not isinstance(row, dict):
            continue
        split = str(row.get("split", "")).lower()
        if split in SPLITS:
            split_counts.setdefault(split, Counter())[row.get("label")] += 1
    data["split_counts"] = {
        split: {label: int(counter[label]) for label in classes if counter[label]}
        for split, counter in split_counts.items()
    }

    skipped = data.get("skipped_classes")
    if isinstance(skipped, dict):
        skipped.pop(REMOVED_LEGACY_LABEL, None)
    data["legacy_bundle_cleanup"] = {
        "removed_class_records": removed_records,
        "removed_class_name": REMOVED_LEGACY_LABEL,
        "initial_checkpoint_excluded": True,
        "note": "Original checkpoint omitted because its output head and sidecar use the prior taxonomy.",
    }
    return data, removed_records


def prune_bundle(source: Path, destination: Path) -> dict:
    source = source.expanduser().resolve()
    destination = destination.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if source == destination:
        raise ValueError("Input and output ZIP must be different files")
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)

    temp_path = None
    removed_images = 0
    removed_checkpoint_files = 0
    removed_records = 0
    manifest_written = False
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{destination.name}.", suffix=".partial",
            dir=destination.parent, delete=False,
        ) as temp:
            temp_path = Path(temp.name)

        with zipfile.ZipFile(source, "r") as zin, zipfile.ZipFile(
            temp_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1,
            allowZip64=True,
        ) as zout:
            bad_member = zin.testzip()
            if bad_member:
                raise ValueError(f"Input ZIP CRC check failed for {bad_member}")
            for info in zin.infolist():
                if info.is_dir():
                    continue
                relative = PurePosixPath(info.filename)
                if relative.parts and relative.parts[0] == "initial_checkpoint":
                    removed_checkpoint_files += 1
                    continue
                if _is_removed_image(relative):
                    removed_images += 1
                    continue
                if relative.name == "source_manifest.json":
                    try:
                        payload = json.loads(zin.read(info).decode("utf-8-sig"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        raise ValueError("Could not parse source_manifest.json") from exc
                    if not isinstance(payload, dict):
                        raise ValueError("source_manifest.json must contain a JSON object")
                    payload, removed_records = _clean_manifest(payload)
                    content = json.dumps(payload, indent=2).encode("utf-8")
                    out_info = copy.copy(info)
                    out_info.compress_type = zipfile.ZIP_DEFLATED
                    zout.writestr(out_info, content, compress_type=zipfile.ZIP_DEFLATED,
                                  compresslevel=1)
                    manifest_written = True
                    continue

                out_info = copy.copy(info)
                out_info.compress_type = zipfile.ZIP_DEFLATED
                with zin.open(info, "r") as reader, zout.open(out_info, "w") as writer:
                    shutil.copyfileobj(reader, writer, length=1024 * 1024)

        if not manifest_written:
            raise ValueError("Input ZIP does not contain source_manifest.json")
        with zipfile.ZipFile(temp_path, "r") as check:
            bad_member = check.testzip()
            if bad_member:
                raise ValueError(f"Output ZIP verification failed for {bad_member}")
            if any(_is_removed_image(PurePosixPath(name)) for name in check.namelist()):
                raise ValueError("Output still contains image files from the removed class")
            if any(PurePosixPath(name).parts[:1] == ("initial_checkpoint",)
                   for name in check.namelist()):
                raise ValueError("Output still contains an old checkpoint directory")
            manifest = json.loads(check.read("source_manifest.json").decode("utf-8"))
            if REMOVED_LEGACY_LABEL in manifest.get("classes", []):
                raise ValueError("Output manifest still lists the removed class")
        temp_path.replace(destination)
        return {
            "output": str(destination),
            "removed_images": removed_images,
            "removed_manifest_records": removed_records,
            "removed_checkpoint_files": removed_checkpoint_files,
            "output_bytes": destination.stat().st_size,
            "original_preserved": True,
        }
    except Exception:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Existing prepared bundle ZIP")
    parser.add_argument("--output", type=Path, required=True, help="New cleaned ZIP; must not exist")
    args = parser.parse_args()
    try:
        result = prune_bundle(args.input, args.output)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
