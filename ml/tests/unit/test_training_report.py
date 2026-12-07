import csv
import json
import sys
import zipfile
from pathlib import Path

from PIL import Image

from smartsort_ml.generate_training_report import main


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_training_report_includes_aluminum_can_across_all_splits(tmp_path, monkeypatch):
    data = tmp_path / "data"
    records = []
    image_ids = {}
    for split in ("train", "val", "test"):
        filename = f"{split}-aluminum-can.jpg"
        image_dir = data / split / "aluminum_can"
        image_dir.mkdir(parents=True)
        Image.new("RGB", (32, 32), (120, 140, 160)).save(image_dir / filename)
        image_id = f"IMG-{Path(filename).stem[:12].upper()}"
        image_ids[split] = image_id
        records.append({
            "split": split,
            "label": "aluminum_can",
            "file": filename,
            "origin": f"{split}-origin.jpg",
            "source": "test fixture",
        })
    (data / "source_manifest.json").write_text(json.dumps({
        "records": records,
        "sources": [],
    }), encoding="utf-8")

    run = tmp_path / "run"
    run.mkdir()
    write_csv(run / "epoch_metrics.csv", [{
        "architecture": "fixture",
        "epoch": 1,
        "train_loss": 0.1,
        "train_accuracy": 1,
        "train_precision_macro": 1,
        "train_recall_macro": 1,
        "train_f1_macro": 1,
        "val_loss": 0.1,
        "val_accuracy": 1,
        "val_precision_macro": 1,
        "val_recall_macro": 1,
        "val_f1_macro": 1,
        "learning_rate_backbone": 0.001,
        "learning_rate_head": 0.01,
    }])
    write_csv(run / "class_epoch_metrics.csv", [
        {
            "architecture": "fixture",
            "epoch": 1,
            "split": split,
            "category": "Aluminum Can",
            "accuracy": 1,
            "loss": 0.1,
            "loss_median": 0.1,
            "loss_p25": 0.1,
            "loss_p75": 0.1,
            "loss_min": 0.1,
            "loss_max": 0.1,
            "precision": 1,
            "recall": 1,
            "f1": 1,
            "support": 1,
        }
        for split in ("training", "validation")
    ])
    write_csv(run / "epoch_image_metrics.csv", [
        {
            "architecture": "fixture",
            "epoch": 1,
            "split": split,
            "image_id": image_ids["train" if split == "training" else "val"],
            "actual_category": "Aluminum Can",
            "predicted_category": "Aluminum Can",
            "confidence": 1,
            "loss": 0.1,
            "correct": 1,
        }
        for split in ("training", "validation")
    ])
    write_csv(run / "test_predictions.csv", [{
        "image_id": image_ids["test"],
        "actual_category": "Aluminum Can",
        "predicted_category": "Aluminum Can",
        "confidence": 1,
        "loss": 0.1,
        "correct": 1,
        "score_Aluminum Can": 1,
    }])
    (run / "test_metrics.json").write_text(json.dumps({
        "categories": ["Aluminum Can"],
        "per_category": {"Aluminum Can": {
            "accuracy": 1,
            "correct_count": 1,
            "support": 1,
            "incorrect_count": 0,
            "precision": 1,
            "recall": 1,
            "f1": 1,
            "auc_roc_ovr": None,
            "average_precision": 1,
            "loss": 0.1,
        }},
        "confusion_matrix": {
            "rows_actual": ["Aluminum Can"],
            "columns_predicted": ["Aluminum Can", "Other model output"],
            "values": [[1, 0]],
        },
        "accuracy": 1,
        "precision_macro": 1,
        "recall_macro": 1,
        "f1_macro": 1,
        "auc_roc_macro_ovr": None,
        "map_macro_ovr": 1,
        "auc_roc_by_category": {"Aluminum Can": None},
    }), encoding="utf-8")
    (run / "architecture_selection.json").write_text(json.dumps({
        "selected_architecture": "fixture",
        "candidates": [],
    }), encoding="utf-8")
    (run / "smart_sort_classifier.metrics.json").write_text(json.dumps({
        "min_epochs": 1,
        "max_epochs": 1,
        "early_stop_patience": 1,
    }), encoding="utf-8")

    output = tmp_path / "report" / "SmartSort_Training_Report.html"
    monkeypatch.setattr(sys, "argv", [
        "generate_training_report.py",
        "--run-dir", str(run),
        "--data", str(data),
        "--output", str(output),
    ])
    main()

    report = output.read_text(encoding="utf-8")
    assert "Aluminum Can" in report
    assert all(image_id in report for image_id in image_ids.values())
    with zipfile.ZipFile(output.with_suffix(".zip")) as archive:
        assert output.name in archive.namelist()
        assert f"thumbnails/{image_ids['test']}.jpg" in archive.namelist()
