"""Train comparable architecture candidates, select by validation, and retain one model.

The independent test set is not touched here. Model selection uses validation
macro-F1, then validation accuracy, then measured CPU inference latency as tie
breakers. Only the selected candidate is subsequently evaluated on test data.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch

from .model_utils import DEFAULT_ARCHITECTURE_SWEEP, build_model, supported_architectures

ML_ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ML_ROOT / "data")
    parser.add_argument("--output", type=Path, default=ML_ROOT / "artifacts" / "models" / "smart_sort_classifier_candidate.pth")
    parser.add_argument("--run-dir", type=Path, default=ML_ROOT / "reports" / "training" / "architecture_sweep")
    parser.add_argument("--architectures", default=DEFAULT_ARCHITECTURE_SWEEP)
    parser.add_argument("--min-epochs", type=int, default=25)
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--early-stop-patience", type=int, default=10)
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--screen-epochs", type=int, default=8,
                        help="Short comparison length; 0 trains every architecture in full")
    parser.add_argument("--finalists", type=int, default=2)
    args = parser.parse_args()
    architectures = [item.strip() for item in args.architectures.split(",") if item.strip()]
    if not architectures or len(set(architectures)) != len(architectures):
        parser.error("Provide a comma-separated list of unique architectures")
    unknown = sorted(set(architectures) - set(supported_architectures()))
    if unknown:
        parser.error(f"Unsupported architectures: {unknown}")
    if args.min_epochs < 25 or args.max_epochs < args.min_epochs or args.max_epochs > 50:
        parser.error("The approved training window is 25 <= min_epochs <= max_epochs <= 50")

    stale_outputs = [args.output, args.output.with_suffix(".classes.json"),
                     args.output.with_suffix(".metrics.json"),
                     args.run_dir / "epoch_metrics.csv",
                     args.run_dir / "epoch_image_metrics.csv",
                     args.run_dir / "class_epoch_metrics.csv",
                     args.run_dir / "candidate_comparison.csv",
                     args.run_dir / "architecture_selection.json"]
    existing = [path for path in stale_outputs if path.exists()]
    if existing:
        parser.error("Refusing to overwrite or mix existing run artifacts: " +
                     ", ".join(str(path) for path in existing) +
                     ". Choose a fresh output path and run directory.")

    if args.screen_epochs < 0 or args.finalists < 1:
        parser.error("--screen-epochs must be >= 0 and --finalists >= 1")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    screening = []
    if args.screen_epochs and len(architectures) > args.finalists:
        screen_dir = args.run_dir / "screening"
        screen_dir.mkdir(exist_ok=False)
        for architecture in architectures:
            checkpoint = screen_dir / f"{architecture}.pth"
            print("Screening candidate:", architecture, flush=True)
            subprocess.run([
                sys.executable, "-m", "smartsort_ml.train_data",
                "--data", str(args.data.resolve()), "--output", str(checkpoint.resolve()),
                "--run-dir", str((screen_dir / architecture).resolve()),
                "--architecture", architecture, "--batch-size", str(args.batch_size),
                "--min-epochs", str(args.screen_epochs), "--max-epochs", str(args.screen_epochs),
            ], check=True)
            metrics = json.loads(checkpoint.with_suffix(".metrics.json").read_text(encoding="utf-8"))
            screening.append({"architecture": architecture, "screen_epochs": args.screen_epochs,
                              "validation_macro_f1": float(metrics["best_val_macro_f1"]),
                              "validation_accuracy": float(metrics["best_val_accuracy"]),
                              "cpu_batch1_latency_ms": float(metrics["cpu_batch1_latency_ms"])})
            checkpoint.unlink()  # weights are not reused; keeps disk use small
        ranked = sorted(screening, key=lambda r: (-r["validation_macro_f1"], -r["validation_accuracy"],
                                                  r["cpu_batch1_latency_ms"]))
        architectures = [r["architecture"] for r in ranked[:args.finalists]]
        print("Finalists for the full 25-50 epoch run:", architectures, flush=True)
    candidate_root = args.run_dir / "architecture_candidates"
    if candidate_root.exists() and any(candidate_root.iterdir()):
        parser.error(f"Candidate output directory is not empty: {candidate_root}")
    candidate_root.mkdir(exist_ok=True)
    results = []
    for architecture in architectures:
        candidate_dir = candidate_root / architecture
        candidate_dir.mkdir(parents=True, exist_ok=True)
        candidate_model = candidate_dir / f"{architecture}.pth"
        if candidate_model.exists():
            raise FileExistsError(f"Candidate output already exists: {candidate_model}")
        command = [
            sys.executable, "-m", "smartsort_ml.train_data",
            "--data", str(args.data.resolve()),
            "--output", str(candidate_model.resolve()),
            "--run-dir", str(args.run_dir.resolve()),
            "--architecture", architecture,
            "--min-epochs", str(args.min_epochs),
            "--max-epochs", str(args.max_epochs),
            "--batch-size", str(args.batch_size),
            "--early-stop-patience", str(args.early_stop_patience),
        ]
        if args.init_checkpoint:
            sidecar = args.init_checkpoint.with_suffix(".classes.json")
            metadata = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else {}
            initial_architecture = metadata.get("architecture", "mobilenet_v2") if isinstance(metadata, dict) else "mobilenet_v2"
            if initial_architecture == architecture:
                command.extend(["--init-checkpoint", str(args.init_checkpoint.resolve())])
            else:
                print(f"Skipping prior checkpoint for {architecture}; it is {initial_architecture}.", flush=True)
        print("Running candidate:", architecture, flush=True)
        subprocess.run(command, check=True)
        metrics_path = candidate_model.with_suffix(".metrics.json")
        metadata_path = candidate_model.with_suffix(".classes.json")
        if not metrics_path.is_file() or not metadata_path.is_file():
            raise RuntimeError(f"Candidate {architecture} did not produce metadata and metrics")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        candidate_model_for_count, _ = build_model(
            architecture, len(metadata["classes"]), pretrained=False
        )
        parameter_count = sum(parameter.numel() for parameter in candidate_model_for_count.parameters())
        del candidate_model_for_count
        results.append({
            "architecture": architecture,
            "checkpoint": candidate_model,
            "metadata": metadata_path,
            "metrics": metrics_path,
            "best_epoch": int(metrics["best_epoch"]),
            "val_macro_f1": float(metrics["best_val_macro_f1"]),
            "val_accuracy": float(metrics["best_val_accuracy"]),
            "cpu_batch1_latency_ms": float(metrics.get("cpu_batch1_latency_ms", float("inf"))),
            "parameter_count": int(parameter_count),
            "completed_epochs": int(metrics.get("completed_epochs", 0)),
        })

    # Validation-only selection; the test split is not passed to candidate runs.
    winner = sorted(results, key=lambda row: (
        -row["val_macro_f1"], -row["val_accuracy"], row["cpu_batch1_latency_ms"]
    ))[0]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(winner["checkpoint"], args.output)
    shutil.copy2(winner["metadata"], args.output.with_suffix(".classes.json"))
    shutil.copy2(winner["metrics"], args.output.with_suffix(".metrics.json"))

    comparison_path = args.run_dir / "candidate_comparison.csv"
    fields = ["architecture", "best_epoch", "completed_epochs", "validation_macro_f1",
              "validation_accuracy", "cpu_batch1_latency_ms", "parameter_count", "selected"]
    with comparison_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in results:
            writer.writerow({
                "architecture": row["architecture"],
                "best_epoch": row["best_epoch"],
                "completed_epochs": row["completed_epochs"],
                "validation_macro_f1": row["val_macro_f1"],
                "validation_accuracy": row["val_accuracy"],
                "cpu_batch1_latency_ms": row["cpu_batch1_latency_ms"],
                "parameter_count": row["parameter_count"],
                "selected": int(row["architecture"] == winner["architecture"]),
            })
    selection = {
        "selected_architecture": winner["architecture"],
        "selection_rule": "highest validation macro-F1; then validation accuracy; then lower CPU batch-1 latency",
        "test_used_for_selection": False,
        "screening": screening,
        "candidates": [{k: v for k, v in row.items() if k not in {"checkpoint", "metadata", "metrics"}}
                       for row in results],
    }
    (args.run_dir / "architecture_selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print(f"Selected {winner['architecture']} by validation results; copied to {args.output}", flush=True)


if __name__ == "__main__":
    main()
