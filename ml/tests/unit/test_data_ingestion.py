import csv
import json
import random
from collections import Counter
from pathlib import Path

import pytest
from PIL import Image

from smartsort_ml import setup_data
from smartsort_ml.split_policy import TEST_LABELS


def save_rgb(path, color=(30, 80, 120), size=(64, 64)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)


def test_original_records_reads_legacy_splits_and_ignores_unknown_folders(tmp_path):
    root = tmp_path / "source"
    save_rgb(root / "train" / "paper" / "p.jpg")
    save_rgb(root / "val" / "plastic_bag" / "b.jpg")
    save_rgb(root / "train" / "unknown-label" / "x.jpg")
    counters = Counter()

    records = list(setup_data.original_records(root, counters))

    assert [(label, path.name) for path, label in records] == [
        ("paper", "p.jpg"),
        ("trash", "b.jpg"),
    ]
    assert counters["unrecognized_original_class_folders"] == 1


def test_cc0_manifest_requires_verified_rights_and_returns_decoded_image(tmp_path):
    image_path = tmp_path / "can.png"
    save_rgb(image_path)
    manifest = tmp_path / "sources.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["path", "label", "license", "source_url", "rights_verified"],
        )
        writer.writeheader()
        writer.writerow({
            "path": image_path.name,
            "label": "aluminum can",
            "license": "cc0",
            "source_url": "https://example.invalid/source",
            "rights_verified": "yes",
        })

    image, label, source_url, resolved_path = next(setup_data.cc0_records(manifest))

    assert image.mode == "RGB"
    assert label == "aluminum_can"
    assert source_url == "https://example.invalid/source"
    assert Path(resolved_path) == image_path

    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["path", "label", "license", "source_url", "rights_verified"],
        )
        writer.writeheader()
        writer.writerow({
            "path": image_path.name,
            "label": "aluminum can",
            "license": "CC-BY-4.0",
            "source_url": "https://example.invalid/source",
            "rights_verified": "yes",
        })
    with pytest.raises(ValueError, match="Non-CC0 or unverified rights"):
        list(setup_data.cc0_records(manifest))


def test_coco_records_resolves_image_and_converts_xywh_box(tmp_path):
    root = tmp_path / "coco"
    image_path = root / "images" / "can.jpg"
    save_rgb(image_path)
    annotations = root / "instances_train.json"
    annotations.parent.mkdir(parents=True, exist_ok=True)
    annotations.write_text(json.dumps({
        "images": [{"id": 1, "file_name": "can.jpg"}],
        "categories": [{"id": 3, "name": "aluminum can"}],
        "annotations": [{"image_id": 1, "category_id": 3, "bbox": [10, 12, 20, 25]}],
    }), encoding="utf-8")

    rows = setup_data.coco_records(root, Counter())

    assert rows == [(image_path, "aluminum_can", (10.0, 12.0, 30.0, 37.0), str(annotations))]


def test_labelme_records_uses_polygon_bounds_and_skips_unmapped_labels(tmp_path):
    root = tmp_path / "labelme"
    image_path = root / "scene.jpg"
    save_rgb(image_path)
    annotation = root / "scene.json"
    annotation.write_text(json.dumps({
        "imagePath": "scene.jpg",
        "shapes": [
            {"label": "glass", "points": [[5, 8], [32, 44], [12, 40]]},
            {"label": "generic plastic", "points": [[1, 1], [60, 60]]},
        ],
    }), encoding="utf-8")
    counters = Counter()

    rows = setup_data.labelme_records(root, counters)

    assert rows == [(image_path, "glass", (5.0, 8.0, 32.0, 44.0), str(annotation))]
    assert counters["unmapped_object_categories"] == 1


def test_yolo_records_resolves_class_order_and_normalized_detection_box(tmp_path):
    root = tmp_path / "yolo"
    image_path = root / "images" / "train" / "scene.jpg"
    save_rgb(image_path)
    config = root / "data.yaml"
    config.write_text("names:\n  0: glass\n  1: generic plastic\n", encoding="utf-8")
    labels = root / "labels" / "train" / "scene.txt"
    labels.parent.mkdir(parents=True)
    labels.write_text("0 0.5 0.5 0.5 0.25\n1 0.5 0.5 0.5 0.5\n", encoding="utf-8")
    counters = Counter()

    rows = setup_data.yolo_records(root, counters)

    assert rows == [(image_path, "glass", (16.0, 24.0, 48.0, 40.0), str(labels))]
    assert counters["unmapped_object_categories"] == 1


def test_dwsd_uses_train_masks_and_never_imports_its_test_split(tmp_path):
    root = tmp_path / "dwsd"
    image_path = root / "Train" / "Image" / "scene_1.jpg"
    save_rgb(image_path)
    mask_path = root / "Train" / "Mask" / "scene_1.png"
    mask_path.parent.mkdir(parents=True)
    mask = Image.new("L", (64, 64), 0)
    for x in range(20, 50):
        for y in range(20, 50):
            mask.putpixel((x, y), 1)
    mask.save(mask_path)

    test_image = root / "Test" / "Image" / "scene_2.jpg"
    save_rgb(test_image)
    test_mask = root / "Test" / "Mask" / "scene_2.png"
    test_mask.parent.mkdir(parents=True)
    mask.save(test_mask)
    counters = Counter()

    rows = setup_data.dwsd_records(root, counters)

    assert rows == [(image_path, "plastic_container", (20, 20, 50, 50), str(mask_path))]
    assert counters["dwsd_reserved_test_masks"] == 1


def test_dwsd_refuses_colorized_masks_instead_of_guessing_palette(tmp_path):
    path = tmp_path / "colored.png"
    mask = Image.new("RGB", (4, 4), (0, 0, 0))
    mask.putpixel((1, 1), (255, 0, 0))
    mask.save(path)
    counters = Counter()

    assert setup_data._dwsd_scalar_mask(path, counters) is None
    assert counters["dwsd_unsupported_colored_masks"] == 1


def make_complete_source(root):
    rng = random.Random(20261206)
    for label in sorted(TEST_LABELS):
        class_dir = root / label
        class_dir.mkdir(parents=True)
        for index in range(25):
            image = Image.frombytes("RGB", (32, 32), rng.randbytes(32 * 32 * 3))
            image.save(class_dir / f"photo-{index:02}.png")


def test_prepare_dry_run_reports_splits_without_moving_source_images(tmp_path):
    raw_data = tmp_path / "data"
    source = tmp_path / "synthetic-source"
    make_complete_source(source)
    source_files = sorted(source.rglob("*.png"))

    manifest = setup_data.prepare(
        raw_data=raw_data,
        add=source,
        license_name="CC0",
        min_class_images=25,
        min_class_origins=8,
        dry_run=True,
    )

    assert manifest["counts"] == {label: 25 for label in sorted(TEST_LABELS)}
    assert len(manifest["records"]) == 200
    assert source.is_dir()
    assert len(list(source.rglob("*.png"))) == len(source_files)
    assert not (raw_data / "train").exists()
    assert not (raw_data / "sources.json").exists()


def test_prepare_publishes_all_splits_and_preserves_original_photo_groups(tmp_path):
    raw_data = tmp_path / "data"
    source = tmp_path / "synthetic-source"
    make_complete_source(source)

    manifest = setup_data.prepare(
        raw_data=raw_data,
        add=source,
        license_name="CC0",
        min_class_images=25,
        min_class_origins=8,
    )

    assert not source.exists()
    assert (raw_data / "sources" / "synthetic-source").is_dir()
    assert (raw_data / "sources.json").is_file()
    assert (raw_data / "source_manifest.json").is_file()
    for split in ("train", "val", "test"):
        assert sum(1 for _ in (raw_data / split).rglob("*.jpg")) > 0
    split_by_origin = {}
    for record in manifest["records"]:
        prior = split_by_origin.setdefault(record["origin"], record["split"])
        assert prior == record["split"]
