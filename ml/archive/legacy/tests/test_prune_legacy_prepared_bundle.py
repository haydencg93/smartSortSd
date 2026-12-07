import json
import zipfile
from pathlib import PurePosixPath

from prune_legacy_prepared_bundle import prune_bundle


def test_prune_bundle_removes_legacy_class_and_old_checkpoint_without_touching_source(tmp_path):
    source = tmp_path / "source.zip"
    destination = tmp_path / "cleaned.zip"
    manifest = {
        "classes": ["cardboard", "light_bulb", "trash"],
        "class_to_idx": {"cardboard": 0, "light_bulb": 1, "trash": 2},
        "counts": {"cardboard": 1, "light_bulb": 1, "trash": 1},
        "split_counts": {
            "train": {"cardboard": 1, "light_bulb": 1, "trash": 1}
        },
        "records": [
            {"label": "cardboard", "split": "train", "file": "a.jpg"},
            {"label": "light_bulb", "split": "train", "file": "b.jpg"},
            {"label": "trash", "split": "train", "file": "c.jpg"},
        ],
        "skipped_classes": {},
    }
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("train/cardboard/a.jpg", b"a")
        archive.writestr("train/light_bulb/b.jpg", b"b")
        archive.writestr("train/trash/c.jpg", b"c")
        archive.writestr("val/trash/d.jpg", b"d")
        archive.writestr("source_manifest.json", json.dumps(manifest))
        archive.writestr("initial_checkpoint/model.pth", b"weights")
        archive.writestr("initial_checkpoint/model.classes.json", b"labels")

    result = prune_bundle(source, destination)
    assert result["removed_images"] == 1
    assert result["removed_manifest_records"] == 1
    assert result["removed_checkpoint_files"] == 2
    assert result["original_preserved"] is True
    assert source.is_file()

    with zipfile.ZipFile(destination) as archive:
        names = archive.namelist()
        assert "train/cardboard/a.jpg" in names
        assert "train/trash/c.jpg" in names
        assert "train/light_bulb/b.jpg" not in names
        assert not any(name.startswith("initial_checkpoint/") for name in names)
        cleaned = json.loads(archive.read("source_manifest.json"))
        assert cleaned["classes"] == ["cardboard", "trash"]
        assert cleaned["counts"] == {"cardboard": 1, "trash": 1}
        assert len(cleaned["records"]) == 2
