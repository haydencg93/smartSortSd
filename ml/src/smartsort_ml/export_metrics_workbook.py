"""Export the append-only Smart Sort CSV/JSON outputs to a formatted Excel workbook.

Install with: python -m pip install XlsxWriter
The epoch CSVs are the live, append-safe record during training; this command
creates a multi-sheet workbook after the selected candidate and final test run.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ML_ROOT = Path(__file__).resolve().parents[2]

import xlsxwriter

REPORT_LABELS = ["Cardboard", "Electronics", "Glass", "Paper", "Trash",
                 "Plastic Container", "Aluminum Can"]

def read_csv(path: Path):
    if not path.is_file(): return []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def numeric_cell(header, value):
    numeric_names = {
        "epoch", "learning_rate_backbone", "learning_rate_head", "train_batch_loss",
        "train_loss", "train_accuracy", "train_precision_macro", "train_recall_macro",
        "train_f1_macro", "val_loss", "val_accuracy", "val_precision_macro",
        "val_recall_macro", "val_f1_macro", "train_images_evaluated", "val_images_evaluated",
        "val_below_50pct_confidence_rate", "epoch_seconds", "confidence", "loss", "correct",
        "validation_macro_f1", "validation_accuracy", "cpu_batch1_latency_ms", "parameter_count",
        "best_epoch", "completed_epochs", "test_image_count", "precision", "recall", "f1",
        "auc_roc_ovr", "average_precision", "loss_median", "loss_p25", "loss_p75",
        "loss_std", "loss_min", "loss_max", "accuracy", "support", "correct_count",
        "incorrect_count", "Value", "Requested test fraction per contributing class", "Actual test images",
    }
    if header not in numeric_names and not header.startswith(("train_", "val_")):
        return value
    try:
        return float(value)
    except (TypeError, ValueError):
        return value


def write_table(workbook, sheet_name, rows, headers=None, *, column_widths=None):
    ws = workbook.add_worksheet(sheet_name[:31])
    header_fmt = workbook.add_format({"bold": True, "font_color": "#FFFFFF", "bg_color": "#23466B",
                                       "border": 0, "valign": "vcenter", "text_wrap": True})
    body_fmt = workbook.add_format({"font_size": 10, "valign": "top"})
    ws.freeze_panes(1, 0)
    if headers is None:
        headers = list(rows[0]) if rows else []
    for col, header in enumerate(headers):
        ws.write(0, col, header, header_fmt)
    for row_index, row in enumerate(rows, start=1):
        values = [row.get(header, "") for header in headers] if isinstance(row, dict) else row
        for col, value in enumerate(values):
            if isinstance(value, (dict, list)):
                value = json.dumps(value, ensure_ascii=False)
            elif value is None:
                value = ""
            elif isinstance(value, str) and value[:1] == "=":
                value = "'" + value
            value = numeric_cell(headers[col], value)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                ws.write_number(row_index, col, value, body_fmt)
            else:
                ws.write(row_index, col, value, body_fmt)
    if headers:
        ws.autofilter(0, 0, max(len(rows), 1), len(headers) - 1)
    for col, header in enumerate(headers):
        width = (column_widths or {}).get(header, min(max(len(str(header)) + 3, 12), 36))
        ws.set_column(col, col, width)
    ws.set_row(0, 30)
    return ws


def write_csv_sheets(workbook, path: Path, base_name: str, *, column_widths=None,
                     max_data_rows: int = 1_000_000):
    """Stream very large per-image CSVs into Excel-safe 1M-row worksheets."""
    if not path.is_file():
        return 0
    total = 0
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames or []
        if not headers:
            return 0
        sheet_index = 0
        ws = None
        body_fmt = workbook.add_format({"font_size": 10, "valign": "top"})
        header_fmt = workbook.add_format({"bold": True, "font_color": "#FFFFFF", "bg_color": "#23466B",
                                           "border": 0, "valign": "vcenter", "text_wrap": True})
        row_in_sheet = 0
        for row in reader:
            if ws is None or row_in_sheet >= max_data_rows:
                sheet_index += 1
                suffix = "" if sheet_index == 1 else f" {sheet_index}"
                ws = workbook.add_worksheet((base_name + suffix)[:31])
                ws.freeze_panes(1, 0)
                for col, header in enumerate(headers):
                    ws.write(0, col, header, header_fmt)
                    width = (column_widths or {}).get(header, min(max(len(str(header)) + 3, 12), 36))
                    ws.set_column(col, col, width)
                ws.set_row(0, 30)
                row_in_sheet = 0
            row_in_sheet += 1
            values = []
            for header in headers:
                value = row.get(header, "")
                value = numeric_cell(header, value)
                values.append(value)
            for col, value in enumerate(values):
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    ws.write_number(row_in_sheet, col, value, body_fmt)
                else:
                    ws.write(row_in_sheet, col, value, body_fmt)
            total += 1
        if ws is not None:
            ws.autofilter(0, 0, row_in_sheet, len(headers) - 1)
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ML_ROOT / "reports" / "training")
    parser.add_argument("--output", type=Path, default=ML_ROOT / "reports" / "training" / "SmartSort_Training_Metrics.xlsx")
    args = parser.parse_args()
    run = args.run_dir
    epochs = read_csv(run / "epoch_metrics.csv")
    test_rows = read_csv(run / "test_predictions.csv")
    test = read_json(run / "test_metrics.json")
    selection = read_json(run / "architecture_selection.json")
    candidates = read_csv(run / "candidate_comparison.csv")
    split = read_json(run / "source_manifest.json").get("split_summary", {})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    wb = xlsxwriter.Workbook(str(args.output), {"constant_memory": True,
                                                  "strings_to_formulas": False,
                                                  "strings_to_urls": False})
    title_fmt = wb.add_format({"bold": True, "font_size": 17, "font_color": "#17324D"})
    label_fmt = wb.add_format({"bold": True, "bg_color": "#EAF0F6", "border": 1})
    percent_fmt = wb.add_format({"num_format": "0.0%"})
    overview = wb.add_worksheet("Overview")
    overview.set_column("A:A", 34)
    overview.set_column("B:B", 28)
    overview.write("A1", "Smart Sort — Model Training and Evaluation", title_fmt)
    overview.write("A3", "Selected architecture", label_fmt)
    overview.write("B3", selection.get("selected_architecture", test.get("architecture", "")))
    for row, (label, value) in enumerate([
        ("Test image count", test.get("test_image_count", "")),
        ("Test accuracy", test.get("accuracy", "")),
        ("Test macro precision", test.get("precision_macro", "")),
        ("Test macro recall / sensitivity", test.get("recall_macro", "")),
        ("Test macro F1", test.get("f1_macro", "")),
        ("Macro AUC-ROC (one-vs-rest)", test.get("auc_roc_macro_ovr", "")),
        ("Macro average precision (mAP, one-vs-rest)", test.get("map_macro_ovr", "")),
        ("Selected model best validation epoch", read_json(run / "smart_sort_classifier.metrics.json").get("best_epoch", "")),
    ], start=5):
        overview.write(row, 0, label, label_fmt)
        if "accuracy" in label.lower() or "precision" in label.lower() or "recall" in label.lower() or "f1" in label.lower() or "auc" in label.lower() or "precision" in label.lower():
            overview.write_number(row, 1, float(value) if value not in (None, "") else 0, percent_fmt)
        else:
            overview.write(row, 1, value)
    overview.write("A15", "Requested evaluated-class split", label_fmt)
    overview.write("B15", "60% training / 20% validation / 20% testing per evaluated class")
    actual = split.get("actual_split_fractions", {})
    for idx, key in enumerate(("train", "val", "test"), start=16):
        overview.write(idx, 0, f"Actual {key} fraction")
        overview.write_number(idx, 1, float(actual.get(key, 0)), percent_fmt)
    overview.write("A20", "Display aggregation", label_fmt)
    overview.write("B20", "Related model outputs are combined into the agreed Electronics and Trash reporting categories. Supporting classes are train/validation only.")
    overview.write("A21", "Metric note", label_fmt)
    overview.write("B21", "mAP is macro one-vs-rest average precision for image classification, not object-detection mAP@IoU.")

    if epochs:
        training_rows = [{k: v for k, v in row.items() if not k.startswith("val_")} for row in epochs]
        validation_rows = [{k: v for k, v in row.items() if not k.startswith("train_")} for row in epochs]
        common_widths = {"architecture": 24, "learning_rate_backbone": 22,
                         "learning_rate_head": 20, "epoch_seconds": 16}
        write_table(wb, "Training Epochs", training_rows, column_widths=common_widths)
        write_table(wb, "Validation Epochs", validation_rows, column_widths=common_widths)
    write_csv_sheets(wb, run / "epoch_image_metrics.csv", "Image Metrics", column_widths={
        "image_id": 25, "architecture": 22, "actual_category": 22,
        "predicted_category": 24, "split": 15,
    })
    write_csv_sheets(wb, run / "class_epoch_metrics.csv", "Class Epoch Metrics", column_widths={
        "architecture": 22, "split": 15, "category": 24, "correct_count": 16,
        "incorrect_count": 18,
    })
    if test_rows:
        write_table(wb, "Test Predictions", test_rows, column_widths={
            "image_id": 25, "actual_category": 23, "predicted_category": 25,
        })
    if candidates:
        write_table(wb, "Architecture Comparison", candidates, column_widths={"architecture": 24})

    if test:
        metrics_rows = [{"Metric": key, "Value": test.get(key, "")}
                        for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro",
                                    "auc_roc_macro_ovr", "map_macro_ovr", "test_image_count")]
        metrics_rows.extend({"Metric": f"{category} {metric}", "Value": value}
                            for category, values in test.get("per_category", {}).items()
                            for metric, value in values.items())
        write_table(wb, "Test Metrics", metrics_rows, ["Metric", "Value"])
        cm = test.get("confusion_matrix", {})
        if cm:
            rows = []
            for label, values in zip(cm["rows_actual"], cm["values"]):
                rows.append({"Actual / Predicted": label} | dict(zip(cm["columns_predicted"], values)))
            write_table(wb, "Confusion Matrix", rows,
                        ["Actual / Predicted"] + cm["columns_predicted"],
                        column_widths={"Actual / Predicted": 23})

    reporting_actual = split.get("test_reporting_actual_counts", {})
    quota_rows = [{
        "Reporting Category": category,
        "Requested test fraction per contributing class": 0.20,
        "Actual test images": int(reporting_actual.get(category, 0)),
    } for category in REPORT_LABELS]
    quota_ws = write_table(wb, "Test Allocation", quota_rows,
                           column_widths={"Reporting Category": 24,
                                          "Requested test fraction per contributing class": 42,
                                          "Actual test images": 20})
    quota_ws.set_column(1, 1, 28, percent_fmt)
    wb.close()
    print(f"Workbook exported: {args.output}")


if __name__ == "__main__":
    main()
