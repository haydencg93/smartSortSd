"""Train one Smart Sort image-classifier candidate.

Training and validation are evaluated once per original image after every epoch
using deterministic (non-randomly augmented) transforms. The training loader still
uses fresh stochastic augmentation while updating weights. The test set is never
read in this script; it is reserved for the selected checkpoint after model
selection on validation macro-F1.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import datasets

from .model_utils import (build_model, configure_fine_tuning, load_checkpoint_state,
                          make_transforms, supported_architectures, transform_config)

ML_ROOT = Path(__file__).resolve().parents[2]

OLD_CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
DISPLAY_MAP = {
    "battery": "Electronics", "electronics": "Electronics",
    "trash": "Trash",
    "cardboard": "Cardboard", "glass": "Glass", "paper": "Paper",
    "plastic_container": "Plastic Container",
    "aluminum_can": "Aluminum Can",
    "metal_can": "Other materials", "rubber": "Other materials",
}
REPORTING_CLASSES = ["Cardboard", "Electronics", "Glass", "Paper", "Trash",
                     "Plastic Container", "Aluminum Can", "Other materials"]


class DatasetWithPath(Dataset):
    def __init__(self, image_folder):
        self.folder = image_folder
    def __len__(self):
        return len(self.folder.samples)
    def __getitem__(self, index):
        image, target = self.folder[index]
        return image, target, self.folder.samples[index][0]


def image_identifier(path: str) -> str:
    """Create a unique report ID without exposing internal class-folder names."""
    # Prepared files are named by content hash, so the ID is stable across machines.
    return f"IMG-{Path(path).stem[:12].upper()}"


def append_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        if needs_header:
            writer.writeheader()
        writer.writerows(rows)
        stream.flush()


def load_imagefolder(root: Path, transform, classes: list[str], *, required: bool = True):
    if not root.is_dir():
        if required:
            raise FileNotFoundError(f"Missing split directory: {root}")
        return None
    ds = datasets.ImageFolder(root, transform=transform)
    unknown = sorted(set(ds.classes) - set(classes))
    if unknown:
        raise ValueError(f"{root} contains labels not present in training: {unknown}")
    class_to_idx = {label: index for index, label in enumerate(classes)}
    reindexed = []
    for path, _old_idx in ds.samples:
        label = Path(path).parent.name
        if label not in class_to_idx:
            raise ValueError(f"Unknown class folder {label!r} in {root}")
        reindexed.append((path, class_to_idx[label]))
    ds.samples = reindexed
    ds.imgs = reindexed
    ds.targets = [target for _, target in reindexed]
    ds.classes = list(classes)
    ds.class_to_idx = class_to_idx
    return ds


def evaluate_epoch(model, folder, loader, classes, device, architecture, epoch, split):
    """Evaluate one deterministic view per original photo and score display outputs.

    Output probabilities are summed into the agreed reporting labels
    (battery and general electronics combine as Electronics). The internal
    argmax is retained only for diagnostic metrics and class-level loss.
    """
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="none")
    y_true_internal, y_pred_internal = [], []
    reporting_true, reporting_pred = [], []
    reporting_confidences, losses_all = [], []
    image_rows = []
    report_to_index = {label: i for i, label in enumerate(REPORTING_CLASSES)}
    with torch.inference_mode():
        for images, labels, paths in loader:
            images = images.to(device)
            labels_device = labels.to(device)
            logits = model(images)
            probabilities = logits.softmax(dim=1)
            internal_predictions = probabilities.argmax(dim=1)
            losses = criterion(logits, labels_device)

            # Sum output probabilities that share the same partner-facing class.
            report_probabilities = torch.zeros(
                (len(labels), len(REPORTING_CLASSES)), dtype=probabilities.dtype,
                device=probabilities.device)
            for internal_index, internal_label in enumerate(classes):
                report_label = DISPLAY_MAP[internal_label]
                report_probabilities[:, report_to_index[report_label]] += probabilities[:, internal_index]
            displayed_predictions = report_probabilities.argmax(dim=1)
            displayed_confidence = report_probabilities.max(dim=1).values

            y_true_internal.extend(labels.tolist())
            y_pred_internal.extend(internal_predictions.cpu().tolist())
            for i, path in enumerate(paths):
                true_idx = int(labels[i])
                display_actual = DISPLAY_MAP[classes[true_idx]]
                display_predicted = REPORTING_CLASSES[int(displayed_predictions[i].cpu())]
                image_rows.append({
                    "architecture": architecture,
                    "epoch": epoch,
                    "split": split,
                    "image_id": image_identifier(path),
                    "confidence": float(displayed_confidence[i].cpu()),
                    "loss": float(losses[i].cpu()),
                    "actual_category": display_actual,
                    "predicted_category": display_predicted,
                    "correct": int(display_actual == display_predicted),
                })
                reporting_true.append(display_actual)
                reporting_pred.append(display_predicted)
                reporting_confidences.append(float(displayed_confidence[i].cpu()))
                losses_all.append(float(losses[i].cpu()))

    if not reporting_true:
        raise ValueError(f"The {split} split is empty")
    p_report, r_report, f_report, support_report = precision_recall_fscore_support(
        reporting_true, reporting_pred, labels=REPORTING_CLASSES, zero_division=0)
    p_internal, r_internal, f_internal, _ = precision_recall_fscore_support(
        y_true_internal, y_pred_internal, labels=list(range(len(classes))), zero_division=0)
    loss_by_category = {}
    for row in image_rows:
        loss_by_category.setdefault(row["actual_category"], []).append(float(row["loss"]))
    per_class = {}
    for i, label in enumerate(REPORTING_CLASSES):
        if support_report[i] <= 0:
            continue
        class_losses = np.asarray(loss_by_category[label], dtype=np.float64)
        correct_count = sum(1 for row in image_rows
                            if row["actual_category"] == label and row["correct"] == 1)
        per_class[label] = {
            "loss": float(np.mean(class_losses)),
            "loss_median": float(np.median(class_losses)),
            "loss_p25": float(np.quantile(class_losses, 0.25)),
            "loss_p75": float(np.quantile(class_losses, 0.75)),
            "loss_std": float(np.std(class_losses)),
            "loss_min": float(np.min(class_losses)),
            "loss_max": float(np.max(class_losses)),
            "accuracy": float(r_report[i]),
            "precision": float(p_report[i]),
            "recall": float(r_report[i]),
            "f1": float(f_report[i]),
            "support": int(support_report[i]),
            "correct_count": int(correct_count),
            "incorrect_count": int(support_report[i] - correct_count),
        }
    supported_mask = support_report > 0
    summary = {
        "loss": float(np.mean(losses_all)),
        "accuracy": float(accuracy_score(reporting_true, reporting_pred)),
        "precision_macro": float(np.mean(p_report[supported_mask])),
        "recall_macro": float(np.mean(r_report[supported_mask])),
        "f1_macro": float(np.mean(f_report[supported_mask])),
        "accuracy_internal": float(accuracy_score(y_true_internal, y_pred_internal)),
        "f1_macro_internal": float(np.mean(f_internal)),
        "below_50pct_confidence_rate": float(np.mean(np.asarray(reporting_confidences) < 0.50)),
        "per_class": per_class,
        "image_count": len(reporting_true),
    }
    return summary, image_rows


def cpu_latency_ms(model, loader, device_threads=1) -> float:
    """Measure batch-1 CPU latency on a small deterministic validation sample."""
    model = model.to("cpu").eval()
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(max(1, int(device_threads)))
        sample = None
        for images, _labels, _paths in loader:
            sample = images[:1].cpu()
            break
        if sample is None:
            return float("nan")
        with torch.inference_mode():
            for _ in range(5):
                model(sample)
            start = time.perf_counter()
            iterations = 30
            for _ in range(iterations):
                model(sample)
            elapsed = time.perf_counter() - start
        return (elapsed / iterations) * 1000.0
    finally:
        torch.set_num_threads(old_threads)


def write_json_atomic(path: Path, value: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ML_ROOT / "data")
    parser.add_argument("--output", type=Path, default=ML_ROOT / "artifacts" / "models" / "smart_sort_classifier_candidate.pth")
    parser.add_argument("--run-dir", type=Path, default=ML_ROOT / "reports" / "training" / "training_run")
    parser.add_argument("--architecture", choices=supported_architectures(), default="mobilenet_v3_large")
    parser.add_argument("--min-epochs", type=int, default=25)
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--fine-tune-depth", choices=("full", "last-stage"), default="full")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--early-stop-patience", type=int, default=10)
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--from-scratch", action="store_true")
    parser.add_argument("--focus-classes", default="cardboard,glass,plastic_container,trash")
    parser.add_argument("--focus-multiplier", type=float, default=1.0)
    parser.add_argument("--overwrite-output", action="store_true")
    args = parser.parse_args()

    if args.output.exists() and not args.overwrite_output:
        parser.error(f"Output already exists: {args.output}; choose a new path or --overwrite-output")
    if args.min_epochs < 1 or args.max_epochs < args.min_epochs:
        parser.error("Require 1 <= --min-epochs <= --max-epochs")
    if args.batch_size < 1 or args.lr <= 0 or args.early_stop_patience < 1:
        parser.error("Batch size, learning rate and early-stop patience must be positive")
    if not 1.0 <= args.focus_multiplier <= 3.0:
        parser.error("--focus-multiplier must be between 1 and 3")
    if args.from_scratch and args.init_checkpoint:
        parser.error("Choose either --from-scratch or --init-checkpoint")
    existing_outputs = [path for path in (args.output, args.output.with_suffix(".classes.json"),
                                           args.output.with_suffix(".metrics.json")) if path.exists()]
    if existing_outputs:
        parser.error("Refusing to overwrite existing candidate outputs: " +
                     ", ".join(str(path) for path in existing_outputs) +
                     ". Choose a fresh output path and run directory.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    manifest_path = args.data / "source_manifest.json"
    if not manifest_path.is_file():
        parser.error(f"Missing dataset manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    classes = list(manifest.get("classes", []))
    if len(classes) < 2 or classes != sorted(set(classes)):
        parser.error("source_manifest.json must contain a sorted list of at least two distinct classes")
    if not all((args.data / split).is_dir() for split in ("train", "val", "test")):
        parser.error("Expected data/train, data/val and data/test; rerun setup_data.py")

    pretrained = not args.from_scratch and not args.init_checkpoint
    model, weights = build_model(args.architecture, len(classes), pretrained=pretrained)
    train_transform, eval_transform, preprocess_cfg = make_transforms(args.architecture, weights)
    train_aug = load_imagefolder(args.data / "train", train_transform, classes)
    train_eval = load_imagefolder(args.data / "train", eval_transform, classes)
    val = load_imagefolder(args.data / "val", eval_transform, classes)
    # Test is intentionally not opened or evaluated in the training/selection loop.
    train_counts = np.bincount(train_aug.targets, minlength=len(classes))
    val_counts = np.bincount(val.targets, minlength=len(classes))
    if (train_counts == 0).any() or (val_counts == 0).any():
        parser.error("Every retained class must have at least one training and validation image")
    if args.init_checkpoint:
        transferred = load_checkpoint_state(model, args.init_checkpoint, args.architecture, classes)
        print("Transferred prior checkpoint rows:", transferred, flush=True)
    else:
        print("Initialization:", "random weights" if args.from_scratch else "ImageNet pretrained", flush=True)

    focus_classes = {part.strip() for part in args.focus_classes.split(",") if part.strip()}
    unknown_focus = focus_classes - set(classes)
    if unknown_focus and args.focus_multiplier != 1.0:
        parser.error(f"Unknown focus classes: {sorted(unknown_focus)}")
    inverse_root = np.sqrt(train_counts.mean() / np.maximum(train_counts, 1))
    inverse_root = np.clip(inverse_root, 0.5, 4.0)
    sample_weights = [float(inverse_root[target]) *
                      (args.focus_multiplier if classes[target] in focus_classes else 1.0)
                      for target in train_aug.targets]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_aug), replacement=True)
    train_loader = DataLoader(train_aug, batch_size=args.batch_size, sampler=sampler,
                              num_workers=args.num_workers, pin_memory=torch.cuda.is_available())
    train_eval_loader = DataLoader(DatasetWithPath(train_eval), batch_size=args.batch_size,
                                   shuffle=False, num_workers=args.num_workers)
    val_loader = DataLoader(DatasetWithPath(val), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Architecture={args.architecture}; device={device}; train={len(train_aug)}; val={len(val)}",
          flush=True)
    backbone_params, head_params = configure_fine_tuning(model, args.architecture, args.fine_tune_depth)
    model = model.to(device)
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": args.lr * (0.1 if args.fine_tune_depth == "full" else 0.2), "name": "backbone"},
        {"params": head_params, "lr": args.lr, "name": "head"},
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3, threshold=0.001,
        threshold_mode="abs", cooldown=1,
        min_lr=[args.lr * 0.001, args.lr * 0.01],
    )
    train_criterion = nn.CrossEntropyLoss()
    best_f1, best_acc, best_epoch, stale_epochs = -1.0, -1.0, None, 0
    best_stopping_f1, best_stopping_accuracy = -1.0, -1.0
    best_validation = None
    history = []
    args.run_dir.mkdir(parents=True, exist_ok=True)
    image_csv = args.run_dir / "epoch_image_metrics.csv"
    epoch_csv = args.run_dir / "epoch_metrics.csv"
    class_csv = args.run_dir / "class_epoch_metrics.csv"
    metrics_path = args.output.with_suffix(".metrics.json")
    classes_path = args.output.with_suffix(".classes.json")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.max_epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        # With a frozen backbone, keep BatchNorm running statistics stable too.
        if args.fine_tune_depth != "full":
            for module in model.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()
        running_loss = 0.0
        seen = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = train_criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(labels)
            seen += len(labels)

        # Deterministic one-pass image-level evaluation. This does not change weights.
        train_summary, train_rows = evaluate_epoch(
            model, train_eval, train_eval_loader, classes, device,
            args.architecture, epoch, "training")
        val_summary, val_rows = evaluate_epoch(
            model, val, val_loader, classes, device,
            args.architecture, epoch, "validation")
        train_batch_loss = running_loss / max(seen, 1)
        train_lr_backbone = float(optimizer.param_groups[0]["lr"])
        train_lr_head = float(optimizer.param_groups[1]["lr"])
        elapsed = time.perf_counter() - epoch_start
        epoch_record = {
            "architecture": args.architecture,
            "epoch": epoch,
            "max_epochs": args.max_epochs,
            "learning_rate_backbone": train_lr_backbone,
            "learning_rate_head": train_lr_head,
            "train_batch_loss": train_batch_loss,
            "train_loss": train_summary["loss"],
            "train_accuracy": train_summary["accuracy"],
            "train_precision_macro": train_summary["precision_macro"],
            "train_recall_macro": train_summary["recall_macro"],
            "train_f1_macro": train_summary["f1_macro"],
            "train_per_class": json.dumps(train_summary["per_class"], separators=(",", ":")),
            "val_loss": val_summary["loss"],
            "val_accuracy": val_summary["accuracy"],
            "val_precision_macro": val_summary["precision_macro"],
            "val_recall_macro": val_summary["recall_macro"],
            "val_f1_macro": val_summary["f1_macro"],
            "val_per_class": json.dumps(val_summary["per_class"], separators=(",", ":")),
            "train_images_evaluated": train_summary["image_count"],
            "val_images_evaluated": val_summary["image_count"],
            "val_below_50pct_confidence_rate": val_summary["below_50pct_confidence_rate"],
            "epoch_seconds": elapsed,
        }
        append_csv(epoch_csv, list(epoch_record), [epoch_record])
        append_csv(image_csv,
                   ["architecture", "epoch", "split", "image_id", "actual_category",
                    "predicted_category", "confidence", "loss", "correct"],
                   train_rows + val_rows)
        class_rows = []
        for split_name, summary in (("training", train_summary), ("validation", val_summary)):
            for category, values in summary["per_class"].items():
                class_rows.append({"architecture": args.architecture, "epoch": epoch,
                                   "split": split_name, "category": category, **values})
        append_csv(class_csv,
                   ["architecture", "epoch", "split", "category", "loss", "loss_median",
                    "loss_p25", "loss_p75", "loss_std", "loss_min", "loss_max", "accuracy",
                    "precision", "recall", "f1", "support", "correct_count", "incorrect_count"],
                   class_rows)
        history.append({
            "epoch": epoch,
            "train": train_summary,
            "train_batch_loss": train_batch_loss,
            "validation": val_summary,
            "learning_rate_backbone": train_lr_backbone,
            "learning_rate_head": train_lr_head,
            "epoch_seconds": elapsed,
        })
        print(f"{args.architecture} epoch {epoch}/{args.max_epochs}: "
              f"train acc={train_summary['accuracy']:.3f} val acc={val_summary['accuracy']:.3f} "
              f"val macro-F1={val_summary['f1_macro']:.3f}", flush=True)

        improved = (val_summary["f1_macro"] > best_f1 + 1e-6 or
                    (abs(val_summary["f1_macro"] - best_f1) <= 1e-6 and
                     val_summary["accuracy"] > best_acc))
        if improved:
            best_f1 = val_summary["f1_macro"]
            best_acc = val_summary["accuracy"]
            best_epoch = epoch
            best_validation = val_summary
            stale_epochs = 0
            torch.save(model.state_dict(), args.output)
            meta = {
                "architecture": args.architecture,
                "classes": classes,
                "pretraining": "prior_checkpoint" if args.init_checkpoint else "none" if args.from_scratch else "torchvision_imagenet",
                "init_checkpoint": str(args.init_checkpoint) if args.init_checkpoint else None,
                "dataset_manifest": "source_manifest.json",
                "preprocess": preprocess_cfg,
                "display_map": DISPLAY_MAP,
                "reporting_categories": REPORTING_CLASSES,
                "training_min_epochs": args.min_epochs,
                "training_max_epochs": args.max_epochs,
            }
            write_json_atomic(classes_path, meta)
        stop_metric_improved = (
            val_summary["f1_macro"] > best_stopping_f1 + 1e-6 or
            val_summary["accuracy"] > best_stopping_accuracy + 1e-6
        )
        best_stopping_f1 = max(best_stopping_f1, val_summary["f1_macro"])
        best_stopping_accuracy = max(best_stopping_accuracy, val_summary["accuracy"])
        if stop_metric_improved:
            stale_epochs = 0
        else:
            stale_epochs += 1

        write_json_atomic(metrics_path, {
            "architecture": args.architecture,
            "classes": classes,
            "best_val_macro_f1": best_f1,
            "best_val_accuracy": best_acc,
            "best_epoch": best_epoch,
            "completed_epochs": epoch,
            "min_epochs": args.min_epochs,
            "max_epochs": args.max_epochs,
            "early_stop_patience": args.early_stop_patience,
            "early_stopping": {"minimum_epochs": args.min_epochs,
                               "maximum_epochs": args.max_epochs,
                               "patience": args.early_stop_patience,
                               "monitors": ["validation.f1_macro", "validation.accuracy"]},
            "scheduler": {"type": "ReduceLROnPlateau", "monitor": "validation.f1_macro",
                          "factor": 0.5, "patience": 3, "cooldown": 1},
            "history": history,
            "fine_tune_depth": args.fine_tune_depth,
            "pretraining": "prior_checkpoint" if args.init_checkpoint else "none" if args.from_scratch else "torchvision_imagenet",
            "reporting_categories": REPORTING_CLASSES,
            "display_map": DISPLAY_MAP,
            "focus_multiplier": args.focus_multiplier,
            "focus_classes": sorted(focus_classes & set(classes)),
            "split_summary": manifest.get("split_summary", {}),
            "test_evaluation_performed": False,
            "best_val_per_class": (best_validation or {}).get("per_class", {}),
            "best_validation": best_validation,
        })
        # Validation macro-F1 drives LR reductions; the independent test split is untouched.
        scheduler.step(val_summary["f1_macro"])
        if epoch >= args.min_epochs and stale_epochs >= args.early_stop_patience:
            print(f"Early stopping after epoch {epoch}; validation macro-F1 did not improve for "
                  f"{stale_epochs} epochs after the minimum.", flush=True)
            break

    # Measure CPU latency only after restoring the best validation-selected weights.
    if best_epoch is None:
        raise RuntimeError("Training did not produce a validation-selected checkpoint")
    state = torch.load(args.output, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    latency = cpu_latency_ms(model, val_loader, device_threads=1)
    final_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    final_metrics["cpu_batch1_latency_ms"] = latency
    final_metrics["best_val_macro_f1"] = best_f1
    final_metrics["best_val_accuracy"] = best_acc
    final_metrics["best_val_per_class"] = (best_validation or {}).get("per_class", {})
    final_metrics["best_validation"] = best_validation
    final_metrics["best_epoch"] = best_epoch
    final_metrics["completed_epochs"] = len(history)
    write_json_atomic(metrics_path, final_metrics)
    print(f"Best checkpoint: {args.output} at epoch {best_epoch}; "
          f"CPU batch-1 latency: {latency:.2f} ms", flush=True)


if __name__ == "__main__":
    main()
