import json
import zipfile
from types import SimpleNamespace

import pytest

from scripts.data.backup_ml_datasets import backup, copy_verified
from scripts.data.download_kaggle_prepared import safe_extract, validate_prepared_root, write_source_index


def test_safe_extract_rejects_archive_path_traversal(tmp_path):
    archive_path = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("../outside.txt", "not allowed")

    with pytest.raises(ValueError, match="Unsafe path"):
        safe_extract(archive_path, tmp_path / "extract")

    assert not (tmp_path / "outside.txt").exists()


def test_prepared_download_validation_and_source_index(tmp_path):
    root = tmp_path / "prepared"
    for split in ("train", "val", "test"):
        (root / split / "aluminum_can").mkdir(parents=True)
    (root / "train" / "aluminum_can" / "can.jpg").write_bytes(b"image")
    (root / "source_manifest.json").write_text(json.dumps({
        "classes": ["aluminum_can", "trash"],
        "records": [{
            "source": "Litterati Collection and Labeling Data (CC0)",
            "split": "train",
            "label": "aluminum_can",
            "file": "can.jpg",
            "origin": "photo-1.jpg",
            "annotation": "photo-1.jpg.json",
            "sha256": "abc123",
        }],
    }), encoding="utf-8")

    manifest = validate_prepared_root(root)
    assert "aluminum_can" in manifest["classes"]
    assert write_source_index(root) == 1
    index = (root / "source_index.csv").read_text(encoding="utf-8")
    assert "Litterati Collection and Labeling Data (CC0)" in index
    assert "can.jpg" in index


def test_backup_copy_verifies_hash_and_preserves_relative_paths(tmp_path):
    repo = tmp_path / "repo"
    source = repo / "ml" / "data" / "source_manifest.json"
    source.parent.mkdir(parents=True)
    source.write_text('{"classes":["aluminum_can"]}', encoding="utf-8")
    destination = tmp_path / "drive" / "backup"

    records = copy_verified(
        [("ml/data", source)],
        repo,
        destination,
    )

    copied = destination / "ml" / "data" / "source_manifest.json"
    assert copied.read_bytes() == source.read_bytes()
    assert records[0]["source"] == "ml/data/source_manifest.json"
    assert records[0]["sha256"]


def test_backup_rejects_destination_on_repository_drive(tmp_path):
    if not tmp_path.drive:
        pytest.skip("Drive-letter check applies to Windows paths.")
    repo = tmp_path / "repo"
    repo.mkdir()

    with pytest.raises(ValueError, match="different drive"):
        backup(SimpleNamespace(repo_root=repo, destination=tmp_path / "backup"))
