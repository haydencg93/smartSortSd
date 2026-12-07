import csv
import hashlib
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[3]
LABELS = sorted({
    "aluminum_can", "battery", "cardboard", "electronics",
    "glass", "paper", "plastic_container", "trash",
})
REPORT_LABELS = [
    "Cardboard", "Electronics", "Glass", "Paper", "Trash",
    "Plastic Container", "Aluminum Can",
]


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


validate_model = load("quiet_validate", "ml/cloud/validate_model.py")
probe_model = load("quiet_probe", "ml/cloud/probe_kaggle_model.py")


class PublisherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.directory = self.root / "candidate"
        self.directory.mkdir()
        self.architecture = "mobilenet_v2"
        from torchvision import models

        model = models.mobilenet_v2(weights=None)
        model.classifier[1] = torch.nn.Linear(model.last_channel, len(LABELS))
        torch.save(model.state_dict(), self.directory / "smart_sort_classifier.pth")
        self.model_sha = hashlib.sha256(
            (self.directory / "smart_sort_classifier.pth").read_bytes()
        ).hexdigest()

        self.write_json("smart_sort_classifier.classes.json", {
            "architecture": self.architecture, "classes": LABELS,
        })
        self.write_json("test_metrics.json", self.make_test_metrics_data())
        self.write_json("source_manifest.json", self.source_manifest())
        self.write_json("architecture_selection.json", {
            "selected_architecture": self.architecture,
            "test_used_for_selection": False,
        })
        self.write_json(
            "smart_sort_classifier.metrics.json",
            self.make_metrics(.91, .88, .92, .90),
        )
        self.write_predictions()
        self.write_class_epoch_metrics()
        for name in ("epoch_metrics.csv", "epoch_image_metrics.csv", "candidate_comparison.csv"):
            (self.directory / name).write_text("header\nvalue\n", encoding="utf-8")
        (self.directory / "SmartSort_Training_Report.html").write_text("<html/>", encoding="utf-8")
        (self.directory / "SmartSort_Training_Metrics.xlsx").write_bytes(b"workbook")
        self.write_provenance()

    def tearDown(self):
        self.temp.cleanup()

    def write_json(self, filename, content):
        (self.directory / filename).write_text(json.dumps(content), encoding="utf-8")

    def make_metrics(self, accuracy, f1, glass_recall, trash_recall):
        recalls = {
            "Cardboard": .9, "Electronics": .9, "Glass": glass_recall,
            "Paper": .9, "Trash": trash_recall, "Plastic Container": .9,
            "Aluminum Can": .9, "Other materials": .9,
        }
        return {
            "classes": LABELS,
            "min_epochs": 25,
            "max_epochs": 25,
            "completed_epochs": 25,
            "best_epoch": 25,
            "best_val_macro_f1": f1,
            "best_val_accuracy": accuracy,
            "best_validation": {
                "f1_macro": f1,
                "accuracy": accuracy,
                "below_50pct_confidence_rate": .01,
                "per_class": {
                    label: {"recall": recall, "support": 5}
                    for label, recall in recalls.items()
                },
            },
            "history": [{"epoch": 25, "validation": {"f1_macro": f1}}],
        }

    def make_test_metrics_data(self):
        counts = {
            "Cardboard": 5, "Electronics": 10, "Glass": 5, "Paper": 5,
            "Trash": 5, "Plastic Container": 5, "Aluminum Can": 5,
        }
        matrix = []
        for label in REPORT_LABELS:
            row = [0] * (len(REPORT_LABELS) + 1)
            row[REPORT_LABELS.index(label)] = counts[label]
            matrix.append(row)
        return {
            "categories": REPORT_LABELS,
            "test_image_count": sum(counts.values()),
            "accuracy": 1.0, "precision_macro": 1.0, "recall_macro": 1.0,
            "f1_macro": 1.0, "auc_roc_macro_ovr": .99, "map_macro_ovr": .99,
            "confusion_matrix": {
                "rows_actual": REPORT_LABELS,
                "columns_predicted": REPORT_LABELS + ["Other model output"],
                "values": matrix,
            },
            "per_category": {
                label: {"support": count} for label, count in counts.items()
            },
        }

    def source_manifest(self):
        test_counts = {label: 5 for label in LABELS}
        return {
            "split_summary": {
                "test_actual_counts": test_counts,
                "test_target_counts": test_counts,
                "per_class_split_counts": {
                    label: {"actual_fractions": {"train": .6, "val": .2, "test": .2}}
                    for label in LABELS
                },
            },
        }

    def write_predictions(self):
        mapping = {
            "cardboard": ["Cardboard"] * 5,
            "electronics": ["Electronics"] * 5,
            "battery": ["Electronics"] * 5,
            "glass": ["Glass"] * 5,
            "paper": ["Paper"] * 5,
            "trash": ["Trash"] * 5,
            "plastic_container": ["Plastic Container"] * 5,
            "aluminum_can": ["Aluminum Can"] * 5,
        }
        path = self.directory / "test_predictions.csv"
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=["actual_category", "predicted_category", "correct"],
            )
            writer.writeheader()
            for category_rows in mapping.values():
                for category in category_rows:
                    writer.writerow({
                        "actual_category": category,
                        "predicted_category": category,
                        "correct": 1,
                    })

    def write_class_epoch_metrics(self):
        fields = [
            "split", "category", "loss", "loss_median", "loss_p25",
            "loss_p75", "accuracy", "precision", "recall", "f1",
        ]
        with (self.directory / "class_epoch_metrics.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for split in ("training", "validation"):
                writer.writerow({
                    "split": split, "category": "Glass", "loss": .1,
                    "loss_median": .1, "loss_p25": .1, "loss_p75": .1,
                    "accuracy": .9, "precision": .9, "recall": .9, "f1": .9,
                })

    def write_provenance(self):
        source_root = ROOT / "ml" / "src" / "smartsort_ml"
        source_names = (
            "train_data.py", "setup_data.py", "model_utils.py", "split_policy.py",
            "benchmark_architectures.py", "evaluate_test.py",
            "generate_training_report.py", "export_metrics_workbook.py", "app.py",
        )
        source_hashes = {
            name: validate_model.sha256_text_file(source_root / name)
            for name in source_names
        }
        runner = ROOT / "ml" / "cloud" / "kaggle_runner.py"
        self.write_json("cloud_run.json", {
            "model_sha256": self.model_sha,
            "source_commit": "a" * 40,
            "dataset_ref": "haydengamble/smartsort-prepared",
            "selected_architecture": self.architecture,
            "runner_source_sha256": validate_model.sha256_text_file(runner),
            "source_hashes": source_hashes,
        })

    def args(self):
        return SimpleNamespace(
            directory=str(self.directory),
            previous=str(self.root / "missing.pth"),
            min_accuracy=.85,
            min_macro_f1=.75,
            min_glass_recall=.80,
            min_trash_recall=.80,
            min_class_recall=.50,
            max_low_confidence_rate=.05,
        )

    def test_low_quality_is_successful_review_not_workflow_error(self):
        self.write_json(
            "smart_sort_classifier.metrics.json",
            self.make_metrics(.772, .651, .743, .667),
        )
        with tempfile.TemporaryDirectory() as output:
            with patch.dict(os.environ, {
                "GITHUB_OUTPUT": str(Path(output) / "out"),
                "GITHUB_STEP_SUMMARY": str(Path(output) / "summary"),
            }):
                approved = validate_model.validate(self.args())
            self.assertFalse(approved)
            self.assertIn("approved=false", (Path(output) / "out").read_text())
            self.assertIn("REJECTED", (Path(output) / "summary").read_text())

    def test_high_quality_approved(self):
        with tempfile.TemporaryDirectory() as output:
            with patch.dict(os.environ, {"GITHUB_OUTPUT": str(Path(output) / "out")}):
                self.assertTrue(validate_model.validate(self.args()))
            self.assertIn("approved=true", (Path(output) / "out").read_text())

    def test_corrupt_model_still_errors_even_if_low_quality(self):
        self.write_json(
            "smart_sort_classifier.metrics.json",
            self.make_metrics(.11, .12, .13, .14),
        )
        provenance = json.loads((self.directory / "cloud_run.json").read_text())
        provenance["model_sha256"] = "0" * 64
        self.write_json("cloud_run.json", provenance)
        with self.assertRaisesRegex(SystemExit, "SHA256"):
            validate_model.validate(self.args())

    def test_policy_and_model_identity_affect_review_key(self):
        args = SimpleNamespace(
            provenance=str(self.directory / "cloud_run.json"),
            kernel="haydengamble/smartsort-gpu-trainer",
            previous=str(self.root / "missing.pth"),
            min_accuracy=.85, min_macro_f1=.75, min_glass_recall=.80,
            min_trash_recall=.80, min_class_recall=.50,
            max_low_confidence_rate=.05, auto_commit="false",
        )
        base = probe_model.run(args)
        self.assertEqual(base, probe_model.run(args))
        args.min_accuracy = .90
        self.assertNotEqual(base, probe_model.run(args))
        args.min_accuracy = .85
        args.auto_commit = "true"
        self.assertNotEqual(base, probe_model.run(args))

    def test_workflow_gates_publishing_and_skips_repeat(self):
        import yaml

        with open(ROOT / ".github/workflows/smartsort-kaggle-publish.yml", encoding="utf-8") as stream:
            workflow = yaml.load(stream, Loader=yaml.BaseLoader)
        steps = workflow["jobs"]["publish"]["steps"]
        publication = next(
            step for step in steps
            if step.get("name", "").startswith("Publish release")
        )
        self.assertIn("steps.verify.outputs.approved == 'true'", publication["if"])
        self.assertTrue(any(step.get("uses", "").startswith("actions/cache/restore") for step in steps))
        self.assertTrue(any(step.get("uses", "").startswith("actions/cache/save") for step in steps))
        self.assertTrue(any(step.get("name") == "Archive Kaggle model candidate" for step in steps))
        self.assertIn("force_recheck", workflow["on"]["workflow_dispatch"]["inputs"])


if __name__ == "__main__":
    unittest.main()
