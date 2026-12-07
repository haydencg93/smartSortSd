"""Evaluate the validation-selected Smart Sort checkpoint on the sealed test split.

The reporting view has seven partner-facing categories. Battery and general
electronics outputs are aggregated as Electronics. The reporting CSV and HTML
never expose internal class names.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, average_precision_score, precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from .model_utils import build_model

ML_ROOT = Path(__file__).resolve().parents[2]

REPORT_LABELS = ["Cardboard", "Electronics", "Glass", "Paper", "Trash",
                 "Plastic Container", "Aluminum Can"]
DISPLAY_MAP = {
    "cardboard": "Cardboard", "electronics": "Electronics", "battery": "Electronics",
    "glass": "Glass", "paper": "Paper", "trash": "Trash",
    "plastic_container": "Plastic Container", "aluminum_can": "Aluminum Can",
}


class DatasetWithPath(Dataset):
    def __init__(self, folder): self.folder = folder
    def __len__(self): return len(self.folder.samples)
    def __getitem__(self, index):
        image, target = self.folder[index]
        return image, target, self.folder.samples[index][0]


def image_identifier(path: str) -> str:
    """Create a unique report ID without exposing internal class-folder names."""
    return f"IMG-{Path(path).stem[:12].upper()}"


def append_predictions(path: Path, rows: list[dict]) -> None:
    fields = ["image_id", "actual_category", "predicted_category", "confidence", "loss", "correct"] + [f"score_{label}" for label in REPORT_LABELS]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ML_ROOT / "data")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ML_ROOT / "reports" / "evaluation")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error("batch size and thread count must be positive")

    metadata_path = args.checkpoint.with_suffix(".classes.json")
    if not metadata_path.is_file():
        parser.error(f"Missing checkpoint metadata: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        parser.error("Checkpoint metadata must be a JSON object")
    architecture = metadata.get("architecture", "mobilenet_v2")
    classes = metadata.get("classes")
    if not isinstance(classes, list) or len(classes) < 2:
        parser.error("Checkpoint metadata has no valid classes list")
    if not (args.data / "test").is_dir():
        parser.error(f"Missing independent test split: {args.data / 'test'}")
    test = datasets.ImageFolder(args.data / "test")
    if not test.samples:
        parser.error("Test split contains no images")
    class_to_idx = {label: index for index, label in enumerate(classes)}
    unknown = sorted(set(test.classes) - set(classes))
    if unknown:
        parser.error(f"Test split contains labels not present in checkpoint: {unknown}")
    reindexed = []
    for path, _ in test.samples:
        label = Path(path).parent.name
        reindexed.append((path, class_to_idx[label]))
    test.samples, test.imgs = reindexed, reindexed
    test.targets = [target for _, target in reindexed]
    test.classes, test.class_to_idx = list(classes), class_to_idx

    prep = metadata.get("preprocess", {})
    image_size = int(prep.get("image_size", 224))
    resize_size = int(prep.get("resize_size", image_size + 32))
    mean = prep.get("mean", [0.485, 0.456, 0.406])
    std = prep.get("std", [0.229, 0.224, 0.225])
    interpolation_name = str(prep.get("interpolation", "bilinear")).lower()
    interpolation = {
        "bilinear": transforms.InterpolationMode.BILINEAR,
        "bicubic": transforms.InterpolationMode.BICUBIC,
        "nearest": transforms.InterpolationMode.NEAREST,
        "lanczos": transforms.InterpolationMode.LANCZOS,
    }.get(interpolation_name, transforms.InterpolationMode.BILINEAR)
    test.transform = transforms.Compose([
        # Match training/validation and local API preprocessing exactly: resize
        # the shorter side, then center-crop, without anisotropically warping.
        transforms.Resize(resize_size, interpolation=interpolation),
        transforms.CenterCrop((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    loader = DataLoader(DatasetWithPath(test), batch_size=args.batch_size,
                        shuffle=False, num_workers=0)

    model, _ = build_model(architecture, len(classes), pretrained=False)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    model.to(device).eval()
    criterion = torch.nn.CrossEntropyLoss(reduction="none")

    y_true, y_pred = [], []
    score_rows = []
    image_rows = []
    with torch.inference_mode():
        for images, labels, paths in loader:
            logits = model(images.to(device))
            probs = logits.softmax(dim=1).cpu().numpy()
            loss = criterion(logits, labels.to(device)).cpu().numpy()
            for index, path in enumerate(paths):
                actual_internal = classes[int(labels[index])]
                actual_display = DISPLAY_MAP.get(actual_internal)
                if actual_display not in REPORT_LABELS:
                    raise ValueError(f"The test split contains a non-reporting class: {actual_internal}")
                # Collapse probabilities by reporting category. Outputs belonging
                # to classes outside the focused test scope remain an explicit
                # 'Other model output' prediction, rather than being hidden.
                class_probabilities = {label: 0.0 for label in REPORT_LABELS}
                other_probability = 0.0
                for internal_index, internal_label in enumerate(classes):
                    mapped = DISPLAY_MAP.get(internal_label)
                    if mapped in class_probabilities:
                        class_probabilities[mapped] += float(probs[index, internal_index])
                    else:
                        other_probability += float(probs[index, internal_index])
                best_label = max(REPORT_LABELS + ["other_model_output"],
                                 key=lambda label: other_probability if label == "other_model_output"
                                 else class_probabilities[label])
                predicted_display = ("Other model output" if best_label == "other_model_output"
                                     else best_label)
                confidence = other_probability if best_label == "other_model_output" else class_probabilities[best_label]
                y_true.append(REPORT_LABELS.index(actual_display))
                y_pred.append(REPORT_LABELS.index(best_label) if best_label in REPORT_LABELS else len(REPORT_LABELS))
                score_rows.append([class_probabilities[label] for label in REPORT_LABELS])
                image_rows.append({
                    "image_id": image_identifier(path),
                    "actual_category": actual_display,
                    "predicted_category": predicted_display,
                    "confidence": float(confidence),
                    "loss": float(loss[index]),
                    "correct": int(actual_display == predicted_display),
                    **{f"score_{label}": class_probabilities[label] for label in REPORT_LABELS},
                })

    y_true_array = np.asarray(y_true)
    y_pred_array = np.asarray(y_pred)
    scores = np.asarray(score_rows)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_array, y_pred_array, labels=list(range(len(REPORT_LABELS))), zero_division=0)
    confusion = np.zeros((len(REPORT_LABELS), len(REPORT_LABELS) + 1), dtype=int)
    for actual, predicted in zip(y_true_array, y_pred_array):
        confusion[int(actual), int(predicted)] += 1
    auc_by_class, ap_by_class = {}, {}
    for index, label in enumerate(REPORT_LABELS):
        binary_true = (y_true_array == index).astype(int)
        auc_by_class[label] = (float(roc_auc_score(binary_true, scores[:, index]))
                               if binary_true.min() != binary_true.max() else None)
        ap_by_class[label] = (float(average_precision_score(binary_true, scores[:, index]))
                              if binary_true.sum() > 0 else None)
    valid_auc = [value for value in auc_by_class.values() if value is not None]
    valid_ap = [value for value in ap_by_class.values() if value is not None]
    loss_by_category = {label: [] for label in REPORT_LABELS}
    for row in image_rows:
        loss_by_category[row["actual_category"]].append(float(row["loss"]))
    per_class = {}
    for i, label in enumerate(REPORT_LABELS):
        class_losses = np.asarray(loss_by_category[label], dtype=np.float64)
        correct_count = sum(1 for row in image_rows
                            if row["actual_category"] == label and row["correct"] == 1)
        per_class[label] = {
            "loss": float(np.mean(class_losses)) if class_losses.size else None,
            "loss_median": float(np.median(class_losses)) if class_losses.size else None,
            "loss_p25": float(np.quantile(class_losses, 0.25)) if class_losses.size else None,
            "loss_p75": float(np.quantile(class_losses, 0.75)) if class_losses.size else None,
            "accuracy": float(recall[i]), "correct_count": int(correct_count),
            "incorrect_count": int(support[i] - correct_count),
            "precision": float(precision[i]), "recall": float(recall[i]),
            "f1": float(f1[i]), "support": int(support[i]),
            "auc_roc_ovr": auc_by_class[label], "average_precision": ap_by_class[label],
        }
    metrics = {
        "architecture": architecture,
        "test_image_count": len(y_true),
        "accuracy": float(accuracy_score(y_true_array, y_pred_array)),
        "precision_macro": float(np.mean(precision)),
        "recall_macro": float(np.mean(recall)),
        "f1_macro": float(np.mean(f1)),
        "auc_roc_macro_ovr": float(np.mean(valid_auc)) if valid_auc else None,
        "map_macro_ovr": float(np.mean(valid_ap)) if valid_ap else None,
        "auc_roc_by_category": auc_by_class,
        "average_precision_by_category": ap_by_class,
        "categories": REPORT_LABELS,
        "confusion_matrix": {
            "rows_actual": REPORT_LABELS,
            "columns_predicted": REPORT_LABELS + ["Other model output"],
            "values": confusion.tolist(),
        },
        "per_category": per_class,
        "metric_definitions": {
            "auc_roc": "Macro one-vs-rest ROC AUC across the seven reporting categories",
            "map": "Macro mean average precision from one-vs-rest image-classification scores; not object-detection mAP@IoU",
            "other_model_output": "A prediction from an internal class outside the seven-category focused test scope; scored as incorrect",
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    append_predictions(args.output_dir / "test_predictions.csv", image_rows)
    (args.output_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({k: metrics[k] for k in ("architecture", "test_image_count", "accuracy",
          "precision_macro", "recall_macro", "f1_macro", "auc_roc_macro_ovr", "map_macro_ovr")}, indent=2))


if __name__ == "__main__":
    main()
