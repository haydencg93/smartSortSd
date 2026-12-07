"""Template: built into one self-contained Kaggle script by build_kernel.py.

KAGGLE_CONFIG and EMBEDDED_SOURCES are provided by the builder. Do not push
This template by itself. Uses the existing smartsort_ml package.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

INPUT_ROOT = Path("/kaggle/input")
WORK_ROOT = Path("/kaggle/working")
MODEL_NAME = "smart_sort_classifier"


def prepared_root(parent):
    """Accept Kaggle's unzipped archive layout with zero, one, or two wrappers."""
    pending = [(parent, 0)]
    while pending:
        p, depth = pending.pop(0)
        if (p / "train").is_dir() and (p / "val").is_dir() and (p / "test").is_dir():
            return p
        if depth < 3 and p.is_dir():
            pending += [(child, depth + 1) for child in sorted(p.iterdir()) if child.is_dir()]
    return None


def sources_root(parent):
    pending = [(parent, 0)]
    while pending:
        p, depth = pending.pop(0)
        if (p / "sources").is_dir() and (p / "sources.json").is_file():
            return p
        if depth < 3 and p.is_dir():
            pending += [(child, depth + 1) for child in sorted(p.iterdir()) if child.is_dir()]
    return None


def unpack_if_necessary(parent, mode):
    probe = prepared_root if mode == "prepared" else sources_root
    found = probe(parent)
    if found:
        return found
    bundles = list(parent.rglob("smartsort_bundle.zip"))
    if len(bundles) != 1:
        raise RuntimeError(f"Could not find {mode} layout or exactly one smartsort_bundle.zip beneath {parent}")
    if mode == "raw":
        raise RuntimeError("Raw image archive not mounted expanded by Kaggle. "
                           "Unpacking the full 10+ GB archive into /kaggle/working may exceed saved disk. "
                           "Upload the raw sources as Kaggle-expanded directories, or use prepared mode.")
    extracted = WORK_ROOT / "_expanded_prepared"
    extracted.mkdir(exist_ok=True)
    # ZipFile.extractall can write paths; validate members first.
    with zipfile.ZipFile(bundles[0]) as z:
        for item in z.infolist():
            dest = (extracted / item.filename).resolve()
            if not dest.is_relative_to(extracted.resolve()):
                raise RuntimeError("Unsafe ZIP member path")
        z.extractall(extracted)
    found = probe(extracted)
    if not found:
        raise RuntimeError("Expanded archive did not contain train/, val/ and test/")
    return found


def resolve_dataset_mount(dataset_ref, input_root=INPUT_ROOT):
    """Resolve Kaggle's flat or owner-qualified dataset mount paths.

    Kaggle may choose /kaggle/input/<slug>, /kaggle/input/<owner>/<slug>,
    or /kaggle/input/datasets/<owner>/<slug> depending on its input layout.
    Never guess a different dataset just because its name looks similar.
    """
    parts = dataset_ref.strip("/").split("/")
    if len(parts) != 2 or not all(parts):
        raise RuntimeError(f"Invalid Kaggle dataset reference: {dataset_ref!r}")
    owner, slug = parts
    candidates = (
        input_root / slug,
        input_root / owner / slug,
        input_root / "datasets" / owner / slug,
        input_root / "datasets" / slug,
    )
    for candidate in candidates:
        if candidate.is_dir():
            print(f"Using Kaggle dataset mount: {candidate}", flush=True)
            return candidate

    # List only nearby directories; do not enumerate thousands of images.
    visible = []
    queue = [(input_root, 0)]
    while queue and len(visible) < 50:
        base, depth = queue.pop(0)
        if not base.is_dir() or depth >= 3:
            continue
        try:
            dirs = sorted(p for p in base.iterdir() if p.is_dir())
        except OSError:
            continue
        for child in dirs:
            visible.append(str(child))
            queue.append((child, depth + 1))
            if len(visible) >= 50:
                break
    raise RuntimeError(
        f"Kaggle dataset {dataset_ref!r} is not mounted at any supported path. "
        f"Checked: {[str(p) for p in candidates]}. "
        f"Visible input directories: {visible or ['(none)']}. "
        "Verify the dataset is READY and the notebook has the dataset "
        "attached (kernel-metadata.json dataset_sources)."
    )


def main():
    config = KAGGLE_CONFIG  # provided by build_kernel.py
    src_dir = WORK_ROOT / "_smartsort_code"
    src_dir.mkdir(parents=True, exist_ok=True)
    for filename, source in EMBEDDED_SOURCES.items():
        destination = src_dir / filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(source, encoding="utf-8")
    (src_dir / "smartsort_ml" / "__init__.py").write_text(
        '"""Embedded Smart Sort ML package."""\n', encoding="utf-8")
    sys.path.insert(0, str(src_dir))

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU available. Check Kaggle accelerator and GPU quota.")
    print("Training GPU:", torch.cuda.get_device_name(0), flush=True)
    dataset_dir = resolve_dataset_mount(config["dataset_ref"])
    data_root = unpack_if_necessary(dataset_dir, config["mode"])

    if config["mode"] == "raw":
        # Kaggle dataset mounts are read-only. Create a disposable workspace that
        # symlinks the original sources, then prepare a separate train/val/test split.
        output_raw = WORK_ROOT / "raw_data"
        links = output_raw / "sources"
        links.mkdir(parents=True, exist_ok=True)
        registry = json.loads((data_root / "sources.json").read_text(encoding="utf-8"))
        expected_sources = {entry["folder"] for entry in registry.get("sources", [])}
        actual_sources = {p.name for p in (data_root / "sources").iterdir() if p.is_dir()}
        if not expected_sources or expected_sources != actual_sources:
            raise RuntimeError("Kaggle raw source folders do not match sources.json")
        for item in (data_root / "sources").iterdir():
            if item.is_dir():
                (links / item.name).symlink_to(item, target_is_directory=True)
        shutil.copy2(data_root / "sources.json", output_raw / "sources.json")
        from smartsort_ml import setup_data
        original_reader = setup_data._read_registered_sources
        def resolved_reader(root, allow_non_cc0):
            sources = original_reader(root, allow_non_cc0)
            for entry in sources:
                entry["path"] = entry["path"].resolve()
            return sources
        setup_data._read_registered_sources = resolved_reader
        print("Preparing leakage-safe 60/20/20 split from registered sources", flush=True)
        setup_data.prepare(raw_data=output_raw)
        data_root = output_raw

    required = [data_root / part for part in ("train", "val", "test")]
    if any(not path.is_dir() for path in required):
        raise RuntimeError(f"Prepared dataset must contain train/, val/ and test/: {required}")
    manifest_path = data_root / "source_manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"Prepared split manifest is missing: {manifest_path}")
    shutil.copy2(manifest_path, WORK_ROOT / "source_manifest.json")

    final_output = WORK_ROOT / f"{MODEL_NAME}.pth"
    initial_sha = None
    sweep_command = [
        sys.executable, "-m", "smartsort_ml.benchmark_architectures",
        "--data", str(data_root),
        "--output", str(final_output),
        "--run-dir", str(WORK_ROOT),
        "--architectures", config["architectures"],
        "--min-epochs", str(config["min_epochs"]),
        "--max-epochs", str(config["max_epochs"]),
        "--batch-size", str(config["batch_size"]),
        "--early-stop-patience", str(config["early_stop_patience"]),
        "--screen-epochs", str(config.get("screen_epochs", 8)),
        "--finalists", str(config.get("finalists", 2)),
    ]
    if config.get("fine_tune", False):
        initial = data_root / "initial_checkpoint" / "smartsort_init.pth"
        initial_sidecar = initial.with_suffix(".classes.json")
        if not initial.is_file() or not initial_sidecar.is_file():
            raise RuntimeError("Fine-tuning was requested but the private dataset bundle lacks "
                               "initial_checkpoint/smartsort_init.pth and its classes sidecar")
        initial_sha = hashlib.sha256(initial.read_bytes()).hexdigest()
        sweep_command.extend(["--init-checkpoint", str(initial)])

    print("Starting architecture comparison:", sweep_command, flush=True)
    child_env = os.environ.copy()
    child_env["PYTHONPATH"] = str(src_dir) + os.pathsep + child_env.get("PYTHONPATH", "")
    subprocess.run(sweep_command, check=True, cwd=WORK_ROOT, env=child_env)
    required_outputs = [final_output, final_output.with_suffix(".classes.json"),
                        final_output.with_suffix(".metrics.json"),
                        WORK_ROOT / "candidate_comparison.csv",
                        WORK_ROOT / "architecture_selection.json",
                        WORK_ROOT / "epoch_metrics.csv",
                        WORK_ROOT / "epoch_image_metrics.csv",
                        WORK_ROOT / "class_epoch_metrics.csv"]
    if any(not path.is_file() for path in required_outputs):
        raise RuntimeError("Architecture comparison did not produce all model and epoch-metric files")

    # The sealed test split is evaluated once, after selecting the best candidate
    # using validation only. It is never passed to the optimizer or selector.
    test_command = [sys.executable, "-m", "smartsort_ml.evaluate_test",
                    "--data", str(data_root), "--checkpoint", str(final_output),
                    "--output-dir", str(WORK_ROOT), "--threads", "1"]
    subprocess.run(test_command, check=True, cwd=WORK_ROOT, env=child_env)
    report_command = [sys.executable, "-m", "smartsort_ml.generate_training_report",
                      "--run-dir", str(WORK_ROOT), "--data", str(data_root),
                      "--output", str(WORK_ROOT / "SmartSort_Training_Report.html")]
    subprocess.run(report_command, check=True, cwd=WORK_ROOT, env=child_env)
    try:
        import xlsxwriter  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "XlsxWriter"], check=True)
    workbook_command = [sys.executable, "-m", "smartsort_ml.export_metrics_workbook",
                        "--run-dir", str(WORK_ROOT),
                        "--output", str(WORK_ROOT / "SmartSort_Training_Metrics.xlsx")]
    subprocess.run(workbook_command, check=True, cwd=WORK_ROOT, env=child_env)

    selected_meta = json.loads(final_output.with_suffix(".classes.json").read_text(encoding="utf-8"))
    selected_metrics = json.loads(final_output.with_suffix(".metrics.json").read_text(encoding="utf-8"))
    test_metrics = json.loads((WORK_ROOT / "test_metrics.json").read_text(encoding="utf-8"))
    split_manifest = json.loads((WORK_ROOT / "source_manifest.json").read_text(encoding="utf-8"))
    source_hashes = {Path(name).name: hashlib.sha256(source.encode("utf-8")).hexdigest()
                     for name, source in EMBEDDED_SOURCES.items()}
    record = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": config["source_commit"],
        "dataset_ref": config["dataset_ref"],
        "mode": config["mode"],
        "architectures_compared": [item.strip() for item in config["architectures"].split(",") if item.strip()],
        "selected_architecture": selected_meta["architecture"],
        "min_epochs": config["min_epochs"],
        "max_epochs": config["max_epochs"],
        "completed_epochs_selected_model": selected_metrics["completed_epochs"],
        "best_epoch": selected_metrics["best_epoch"],
        "batch_size": config["batch_size"],
        "fine_tune": bool(config.get("fine_tune", False)),
        "initial_checkpoint_sha256": initial_sha,
        "model_sha256": hashlib.sha256(final_output.read_bytes()).hexdigest(),
        "test_metrics_sha256": hashlib.sha256((WORK_ROOT / "test_metrics.json").read_bytes()).hexdigest(),
        "epoch_metrics_sha256": hashlib.sha256((WORK_ROOT / "epoch_metrics.csv").read_bytes()).hexdigest(),
        "epoch_image_metrics_sha256": hashlib.sha256((WORK_ROOT / "epoch_image_metrics.csv").read_bytes()).hexdigest(),
        "class_epoch_metrics_sha256": hashlib.sha256((WORK_ROOT / "class_epoch_metrics.csv").read_bytes()).hexdigest(),
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["f1_macro"],
        "cpu_batch1_latency_ms": selected_metrics.get("cpu_batch1_latency_ms"),
        "split_summary": split_manifest.get("split_summary", {}),
        "source_hashes": source_hashes,
        "training_source_sha256": source_hashes["train_data.py"],
        "setup_source_sha256": source_hashes["setup_data.py"],
        "model_utils_source_sha256": source_hashes["model_utils.py"],
        "split_policy_source_sha256": source_hashes["split_policy.py"],
        "runner_source_sha256": config.get("runner_source_sha256"),
    }
    (WORK_ROOT / "cloud_run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")

    # Keep the final candidate and auditable CSV/report artifacts, but discard
    # per-candidate weight copies to avoid bloating the saved Kaggle output.
    candidate_dir = WORK_ROOT / "architecture_candidates"
    if candidate_dir.is_dir():
        shutil.rmtree(candidate_dir)
    # Thumbnails are inside SmartSort_Training_Report.zip; drop the loose copies.
    for loose in ("thumbnails", "screening"):
        if (WORK_ROOT / loose).is_dir():
            shutil.rmtree(WORK_ROOT / loose)
    if config["mode"] == "raw" and (WORK_ROOT / "raw_data").is_dir():
        shutil.rmtree(WORK_ROOT / "raw_data")
    if (WORK_ROOT / "_expanded_prepared").is_dir():
        shutil.rmtree(WORK_ROOT / "_expanded_prepared")
    shutil.rmtree(src_dir)
    artifacts = [p.name for p in WORK_ROOT.iterdir() if p.is_file()]
    print("Smart Sort training and test evaluation completed. Saved artifacts:", artifacts, flush=True)
    print("Run provenance:", record, flush=True)


def find_benchmark_root(dataset_mount):
    """Support Kaggle auto-extracted archives and ZIP files preserved on mounts."""
    pending = [(dataset_mount, 0)]
    while pending:
        parent, depth = pending.pop(0)
        if (parent / 'manifest.csv').is_file() and (parent / 'images').is_dir():
            return parent
        if depth < 4:
            pending.extend((p, depth + 1) for p in sorted(parent.iterdir())
                           if p.is_dir())
    archives = sorted(dataset_mount.rglob('smartsort_450_benchmark.zip'))
    if len(archives) != 1:
        raise RuntimeError(f'No benchmark/manifest.csv + images/ or single 450 ZIP in {dataset_mount}')
    target = WORK_ROOT / '_benchmark_extract'
    target.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(archives[0]) as archive:
        for info in archive.infolist():
            candidate = (target / info.filename).resolve()
            if not candidate.is_relative_to(target.resolve()):
                raise RuntimeError('Invalid ZIP path traversal')
        archive.extractall(target)
    return find_benchmark_root(target)


def find_benchmark_model(kernel_source, benchmark_mount):
    """Select the named training kernel's output, never the original nine-class model."""
    source_slug = kernel_source.split('/')[-1]
    # Kaggle mounts notebook output under its slug (sometimes inside owner/...).
    roots = [p for p in INPUT_ROOT.iterdir() if p.is_dir() and source_slug in p.name]
    roots.extend(p for p in INPUT_ROOT.glob('*/*') if p.is_dir() and source_slug in p.name)
    roots.extend(p for p in INPUT_ROOT.glob('*/*/*') if p.is_dir() and source_slug in p.name)
    seen = set()
    candidates = []
    for root in roots:
        if root.resolve() in seen or root.resolve() == benchmark_mount.resolve():
            continue
        seen.add(root.resolve())
        candidates.extend(root.rglob(f'{MODEL_NAME}.pth'))
    candidates = [p for p in candidates if p.with_suffix('.classes.json').is_file()]
    unique = list({p.resolve():p for p in candidates}.values())
    if len(unique) != 1:
        raise RuntimeError(f'Expected exactly one candidate checkpoint from kernel {kernel_source}; '
                           f'found {len(unique)}. Mounted input dirs: '
                           f'{[p.name for p in INPUT_ROOT.iterdir() if p.is_dir()]}')
    return unique[0]


def portable_benchmark_report(result_dir, root):
    """Create local thumbnails and replace Kaggle-only image URLs in the HTML report."""
    import csv
    import html as html_lib
    from PIL import Image, ImageOps
    report = result_dir / 'SmartSort_450_Material_Only_Report.html'
    thumbs = result_dir / 'thumbnails'
    thumbs.mkdir(exist_ok=True)
    body = report.read_text(encoding='utf-8')
    with (result_dir / 'results.csv').open(newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            source = (root / 'images' / row['image']).resolve()
            if not source.is_file():
                raise RuntimeError(f'Original benchmark image missing: {source}')
            thumb_name = row['id'] + '.jpg'
            thumb = thumbs / thumb_name
            with Image.open(source) as opened:
                im = ImageOps.exif_transpose(opened).convert('RGB')
                im.thumbnail((192, 152))
                im.save(thumb, format='JPEG', quality=78, optimize=True)
            body = body.replace(html_lib.escape(source.as_uri(), quote=True),
                                f'thumbnails/{thumb_name}')
    report.write_text(body, encoding='utf-8')
    print(f'Portable report: {report} ({len(list(thumbs.iterdir()))} thumbnails)', flush=True)


def run_benchmark():
    """Cloud inference only: no training, no checkpoint update, CPU is sufficient."""
    config = KAGGLE_CONFIG
    dataset_mount = resolve_dataset_mount(config['dataset_ref'])
    root = find_benchmark_root(dataset_mount)
    checkpoint = find_benchmark_model(config['kernel_source'], dataset_mount)
    output = WORK_ROOT / 'smartsort_450_results'
    script_dir = WORK_ROOT / '_smartsort_benchmark_code'
    script_dir.mkdir(exist_ok=False)
    script = script_dir / 'evaluate_downloaded_450.py'
    script.write_text(EMBEDDED_SOURCES['evaluate_downloaded_450.py'], encoding='utf-8')
    command = [sys.executable, str(script), '--root', str(root),
               '--checkpoint', str(checkpoint), '--device', 'cpu',
               '--threads', '4', '--output', str(output)]
    index = root / 'training_hash_index.csv'
    if index.is_file():
        command.extend(['--training-index', str(index)])
    print('Running inference-only benchmark using:', checkpoint, flush=True)
    subprocess.run(command, check=True, cwd=WORK_ROOT)
    portable_benchmark_report(output, root)
    provenance = {'training_performed': False, 'source_kernel': config['kernel_source'],
                  'dataset': config['dataset_ref'],
                  'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  'completed_at_utc': datetime.now(timezone.utc).isoformat()}
    (output / 'cloud_provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    shutil.rmtree(script_dir)
    if (WORK_ROOT / '_benchmark_extract').is_dir():
        shutil.rmtree(WORK_ROOT / '_benchmark_extract')
    print('BENCHMARK COMPLETE, no training:', output, flush=True)


if __name__ == "__main__":
    if KAGGLE_CONFIG.get('mode') == 'benchmark':
        run_benchmark()
    else:
        main()
