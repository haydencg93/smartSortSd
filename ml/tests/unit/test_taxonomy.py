import json
from pathlib import Path

from smartsort_ml.setup_data import CLASSES, normalize_label, tags_to_material


def test_supported_taxonomy_has_unique_labels_and_no_unmapped_class_leakage():
    assert len(CLASSES) == len(set(CLASSES))
    assert "trash" in CLASSES
    assert "plastic_container" in CLASSES
    assert "carton" not in CLASSES
    assert normalize_label("carton") is None
    assert normalize_label("tetrapak") is None
    assert normalize_label("metal can") == "metal_can"
    assert normalize_label("aluminum can") == "aluminum_can"
    assert normalize_label("aluminium beverage can") == "aluminum_can"
    assert normalize_label("pop can") == "aluminum_can"
    assert normalize_label("beverage can") == "metal_can"
    assert normalize_label("aluminum") is None
    assert normalize_label("rubber") == "rubber"
    assert normalize_label("unrecognized material") is None


def test_uiowa_aluminum_can_rule_is_separate_and_requires_clean_empty_items():
    rules_path = Path(__file__).resolve().parents[2] / "config" / "rules" / "uiowa.json"
    rules = json.loads(rules_path.read_text(encoding="utf-8"))
    rule = rules["locations"]["uiowa"]["rules"]["aluminum_can"]

    assert rule["disposal"] == "recycling"
    assert rule["requires_clean_dry_empty"] is True
    assert "cannot confirm" in rule["instructions"].lower()


def test_paper_and_cardboard_share_the_same_uiowa_disposal_action():
    rules_path = Path(__file__).resolve().parents[2] / "config" / "rules" / "uiowa.json"
    rules = json.loads(rules_path.read_text(encoding="utf-8"))["locations"]["uiowa"]["rules"]

    assert rules["paper"]["disposal"] == rules["cardboard"]["disposal"] == "recycling"


def test_legacy_flexible_item_folder_names_normalize_to_trash():
    for value in ("plastic bag", "plastic_bag", "shopping bag", "carrier bag", "bin bag"):
        assert normalize_label(value) == "trash"


def test_generic_plastic_is_not_guessed_as_a_rigid_container():
    assert normalize_label("plastic") is None


def test_approved_material_object_pairs_are_specific():
    cases = {
        "bottle": "plastic_container",
        "container": "plastic_container",
        "cup": "plastic_container",
        "bag": "trash",
        "carrierbag": "trash",
        "binbag": "trash",
    }
    for object_name, expected in cases.items():
        tags = [
            {"name": "Material", "value": "plastic"},
            {"name": "Object", "value": object_name},
        ]
        assert tags_to_material(tags) == expected


def test_unapproved_material_object_pairs_are_not_guessed():
    tags = [
        {"name": "Material", "value": "plastic"},
        {"name": "Object", "value": "wrapper"},
    ]
    assert tags_to_material(tags) is None


def test_prepared_archive_import_preserves_origin_and_folds_legacy_bags(tmp_path):
    import json
    from collections import Counter
    from PIL import Image
    from smartsort_ml.setup_data import prepared_bundle_records

    root = tmp_path / "prepared"
    bag_dir = root / "train" / "plastic_bag"
    unsupported_dir = root / "train" / "unsupported_legacy_label"
    bag_dir.mkdir(parents=True)
    unsupported_dir.mkdir(parents=True)
    Image.new("RGB", (32, 32), (100, 120, 140)).save(bag_dir / "bag.jpg")
    Image.new("RGB", (32, 32), (140, 120, 100)).save(unsupported_dir / "old.jpg")
    manifest = {
        "license_policy": "MIXED / not verified CC0: explicitly allowed",
        "sources": [{"folder": "inherited", "license": "CC-BY-4.0"}],
        "records": [
            {"label": "plastic_bag", "split": "train", "file": "bag.jpg",
             "origin": "original-source/photo-1.jpg", "source": "old source"},
            {"label": "unsupported_legacy_label", "split": "train", "file": "old.jpg",
             "origin": "original-source/photo-2.jpg", "source": "old source"},
        ],
    }
    (root / "source_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    counters = Counter()
    rows = list(prepared_bundle_records(root, counters))
    assert len(rows) == 1
    image, label, origin, source, annotation = rows[0]
    assert label == "trash"
    assert origin == "original-source/photo-1.jpg"
    assert counters["prepared_manifest_records_skipped_unmapped"] == 1


def test_mixed_prepared_archive_preserves_license_policy_and_rejects_relabeling(tmp_path):
    import json
    import pytest
    from smartsort_ml.setup_data import license_for

    root = tmp_path / "prepared"
    (root / "train").mkdir(parents=True)
    (root / "val").mkdir()
    (root / "source_manifest.json").write_text(json.dumps({
        "license_policy": "MIXED / not verified CC0: explicitly allowed",
        "sources": [{"folder": "inherited", "license": "CC-BY-4.0"}],
    }), encoding="utf-8")

    kind, license_name = license_for(root, None, allow_non_cc0=False)
    assert kind == "prepared_class_folders"
    assert license_name == "MIXED-PROVENANCE"
    with pytest.raises(ValueError, match="multiple inherited source licenses"):
        license_for(root, "CC0", allow_non_cc0=True)


def test_generic_supervisely_litter_title_does_not_override_material_tags(tmp_path):
    import json
    from collections import Counter
    from pathlib import Path
    from PIL import Image
    from smartsort_ml.setup_data import supervisely_records

    root = tmp_path / "litterati"
    ann_dir = root / "ds0" / "ann"
    img_dir = root / "ds0" / "img"
    ann_dir.mkdir(parents=True)
    img_dir.mkdir(parents=True)

    def add_annotation(stem, object_name, material_name):
        Image.new("RGB", (40, 40), (120, 130, 140)).save(img_dir / f"{stem}.jpg")
        payload = {
            "objects": [{
                "classTitle": "litter",
                "tags": [
                    {"name": "Object", "value": object_name},
                    {"name": "Material", "value": material_name},
                ],
                "points": {"exterior": [[2, 2], [38, 38]]},
            }]
        }
        (ann_dir / f"{stem}.jpg.json").write_text(json.dumps(payload), encoding="utf-8")

    add_annotation("plastic-bottle", "bottle", "plastic")
    add_annotation("plastic-bag", "bag", "plastic")
    add_annotation("ambiguous-plastic", "other", "plastic")
    add_annotation("aluminum-can", "can", "aluminum")
    add_annotation("aluminium-can", "can", "aluminium")

    counters = Counter()
    rows = supervisely_records(root, counters)
    labels = {Path(annotation).name: label for _image, label, _box, annotation in rows}
    assert labels == {
        "plastic-bottle.jpg.json": "plastic_container",
        "plastic-bag.jpg.json": "trash",
        "aluminum-can.jpg.json": "aluminum_can",
        "aluminium-can.jpg.json": "aluminum_can",
    }
    assert normalize_label("litter") is None
