#!/usr/bin/env python3
"""Make a PRIVATE Kaggle upload bundle from Smart Sort's local dataset folder.

Only packs local files; does not upload, move, or delete originals. Everything is
streamed to the selected destination (keep all outputs on C: in Smart Sort).
With --init-checkpoint, also bundles a COPY of the existing checkpoint and its
classes.json for a private Kaggle fine-tuning run. Input files are unchanged.
"""
import argparse
import csv
from collections import Counter
import json
import shutil
import zipfile
from pathlib import Path



def collect_declared_licenses(source_entries):
    """Flatten inherited source provenance; wrapper labels are not licenses."""
    found = set()
    pending = list(source_entries) if isinstance(source_entries, list) else []
    while pending:
        item = pending.pop()
        if not isinstance(item, dict):
            continue
        license_name = str(item.get("license", "UNVERIFIED"))
        if license_name and license_name != "MIXED-PROVENANCE":
            found.add(license_name)
        inherited = item.get("inherited_sources", [])
        if isinstance(inherited, list):
            pending.extend(inherited)
    return sorted(found)

def pack(args):
    if args.mode == "benchmark":
        return pack_benchmark(args)
    if not args.raw_data:
        raise SystemExit("--raw-data is required for prepared/raw modes")
    raw = Path(args.raw_data).expanduser().resolve()
    dest = Path(args.destination).expanduser().resolve()
    if not raw.is_dir():
        raise SystemExit(f"Missing Smart Sort dataset directory: {raw}")
    if dest == raw or raw in dest.parents:
        raise SystemExit("Destination must be outside the dataset root (never package your output into itself).")
    if args.mode == "prepared":
        required = [raw / "train", raw / "val", raw / "test"]
        if not all(p.is_dir() for p in required):
            raise SystemExit("Missing data/train, data/val or data/test. Run the data preparation module first.")
        folders = ["train", "val", "test"]
        extras = ["source_manifest.json"]
    else:
        required = [raw / "sources", raw / "sources.json"]
        if not required[0].is_dir() or not required[1].is_file():
            raise SystemExit("Raw mode requires data/sources and data/sources.json.")
        registry = json.loads((raw / "sources.json").read_text(encoding="utf-8"))
        names = {p.get("folder") for p in registry.get("sources", [])}
        actual = {p.name for p in (raw / "sources").iterdir() if p.is_dir()}
        if names != actual or not names:
            raise SystemExit("sources.json and sources/ disagree; fix source registration before uploading.")
        folders = ["sources"]
        extras = ["sources.json"]
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / "smartsort_bundle.zip"
    meta_file = dest / "dataset-metadata.json"
    if archive.exists() or meta_file.exists():
        raise SystemExit("Output ZIP or metadata already exists. Use a new empty output folder to protect older uploads.")
    init_checkpoint = Path(args.init_checkpoint).expanduser().resolve() if getattr(args, 'init_checkpoint', None) else None
    if init_checkpoint:
        sidecar = init_checkpoint.with_suffix('.classes.json')
        if not init_checkpoint.is_file() or not sidecar.is_file():
            raise SystemExit('Fine-tuning requires existing .pth and matching .classes.json sidecar')
        import sys
        import torch
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        try:
            from smartsort_ml.model_utils import SPECS
            checkpoint_state = torch.load(init_checkpoint, map_location='cpu', weights_only=True)
            if isinstance(checkpoint_state, dict) and 'model_state_dict' in checkpoint_state:
                checkpoint_state = checkpoint_state['model_state_dict']
            metadata = json.loads(sidecar.read_text(encoding='utf-8'))
            labels = metadata.get('classes') if isinstance(metadata, dict) else metadata
            architecture = metadata.get('architecture', 'mobilenet_v2') if isinstance(metadata, dict) else 'mobilenet_v2'
            if architecture not in SPECS:
                raise ValueError(f'Unsupported initial architecture: {architecture}')
            head_key = SPECS[architecture].head_path + '.weight'
            if head_key not in checkpoint_state:
                raise ValueError(f'Checkpoint has no classifier tensor {head_key}')
            outputs = checkpoint_state[head_key].shape[0]
            if not isinstance(labels, list) or len(labels) != outputs:
                raise ValueError('Class sidecar does not match checkpoint output count')
        except (KeyError, ValueError, RuntimeError, TypeError, ImportError) as exc:
            raise SystemExit(f'Invalid initial checkpoint: {exc}') from exc
    n_files = 0
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as z:
        for folder in folders:
            for p in sorted((raw / folder).rglob("*")):
                if p.is_file() and not p.is_symlink():
                    z.write(p, arcname=p.relative_to(raw).as_posix())
                    n_files += 1
        for file in extras:
            p = raw / file
            if p.is_file():
                z.write(p, arcname=file)
                n_files += 1
        if init_checkpoint:
            # Fixed artifact names simplify resolution in Kaggle's read-only mount.
            z.write(init_checkpoint, 'initial_checkpoint/smartsort_init.pth')
            z.write(sidecar, 'initial_checkpoint/smartsort_init.classes.json')
            n_files += 2
    if n_files == 0:
        archive.unlink(missing_ok=True)
        raise SystemExit("Nothing to package")
    # The prepared dataset can now contain imported CC BY sources as well as
    # MIT and CC0. Describe what its OWN source manifest declares; never label
    # the combined archive as freely redistributable or CC0-only.
    provenance = raw / ('source_manifest.json' if args.mode == 'prepared' else 'sources.json')
    source_info = json.loads(provenance.read_text(encoding='utf-8')) if provenance.is_file() else {}
    declared = collect_declared_licenses(source_info.get('sources', []))
    license_summary = ', '.join(declared) if declared else 'not available'
    meta = {
        "title": args.title,
        "id": f"{args.owner}/{args.slug}",
        "licenses": [{"name": "other"}],
        "description": (
            f"PRIVATE Smart Sort ML dataset ({args.mode}; 60/20/20 train/validation/test). "
            f"Declared source licenses: {license_summary}. "
            "Contains mixed-license images; confirm each source's permitted use and "
            "attribution obligations before sharing. Per-source provenance and license "
            "declarations are in the source manifest included with this bundle. "
            "The combined archive is NOT CC0-only."
        )[:1000],
    }
    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Packaged {n_files} files into {archive} ({archive.stat().st_size / 1024**3:.2f} GiB)")
    print(f"Metadata: {meta_file}")
    print("No dataset was uploaded and no input data was changed.")


def pack_benchmark(args):
    """Package the external benchmark using the current operational taxonomy.

    Historical bag-labelled test photos are folded into Trash; the removed
    source category is not emitted as a folder or manifest label.
    """
    import io
    if not args.benchmark_root:
        raise SystemExit("--benchmark-root is required for benchmark mode")
    root = args.benchmark_root.expanduser().resolve()
    dest = Path(args.destination).expanduser().resolve()
    manifest = root / 'manifest.csv'
    images = root / 'images'
    if not manifest.is_file() or not images.is_dir():
        raise SystemExit(f"Missing benchmark manifest.csv or images/ under {root}")
    if root == dest or root in dest.parents:
        raise SystemExit("Output must be outside the external benchmark root")

    classes = {'battery', 'cardboard', 'electronics', 'glass', 'paper',
               'plastic_container', 'trash'}
    counts = Counter()
    selected = []
    normalized_rows = []
    ids, source_paths, target_paths = set(), set(), set()
    with manifest.open(newline='', encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
        fieldnames = list(rows[0]) if rows else []

    for row in rows:
        source_label = row.get('expected_material', '').strip()
        source_relative = Path(row.get('image', '').replace('\\', '/'))
        row_id = row.get('id', '').strip()
        normalized_source = ' '.join(source_label.lower().replace('_', ' ').replace('-', ' ').split())
        if normalized_source in {'plastic bag', 'shopping bag', 'grocery bag', 'carrier bag', 'bin bag'}:
            target_label = 'trash'
        elif normalized_source in classes:
            target_label = normalized_source
        else:
            # This excludes unsupported legacy categories rather than
            # accidentally incorporating them into a displayed test class.
            continue

        if (source_relative.is_absolute() or '..' in source_relative.parts
                or len(source_relative.parts) != 2 or source_relative.parts[0] != source_label
                or source_relative.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}):
            raise SystemExit(f"Invalid benchmark label/path: {row}")
        image = images / source_relative
        if not image.is_file() or not row_id or row_id in ids or source_relative.as_posix() in source_paths:
            raise SystemExit(f"Missing or duplicated benchmark image/id: {source_relative}")
        target_relative = Path(target_label) / f"{row_id}{source_relative.suffix.lower()}"
        if target_relative.as_posix() in target_paths:
            raise SystemExit(f"Duplicate normalized benchmark path: {target_relative}")
        ids.add(row_id)
        source_paths.add(source_relative.as_posix())
        target_paths.add(target_relative.as_posix())
        counts[target_label] += 1
        selected.append((image, target_relative))
        normalized_rows.append(dict(row, expected_material=target_label,
                                    image=target_relative.as_posix()))

    if not selected or any(counts[label] < 5 for label in classes):
        raise SystemExit(f"External benchmark lacks enough examples in a required class: {dict(counts)}")
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / 'smartsort_450_benchmark.zip'
    meta_file = dest / 'dataset-metadata.json'
    if archive.exists() or meta_file.exists():
        raise SystemExit('Benchmark upload already exists; use a new destination to avoid overwriting')

    manifest_buffer = io.StringIO(newline='')
    writer = csv.DictWriter(manifest_buffer, fieldnames=fieldnames, extrasaction='ignore')
    writer.writeheader()
    writer.writerows(normalized_rows)

    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED,
                         compresslevel=1, allowZip64=True) as bundle:
        bundle.writestr('benchmark/manifest.csv', manifest_buffer.getvalue())
        for image, relative in selected:
            bundle.write(image, 'benchmark/images/' + relative.as_posix())
        for extra in ('training_hash_index.csv', 'public_sources.csv'):
            path = root / extra
            if path.is_file():
                bundle.write(path, 'benchmark/' + extra)

    meta_file.write_text(json.dumps({
        'title': args.title if args.title != 'Smart Sort Private Training Images'
                 else 'Smart Sort Private External Material Benchmark',
        'id': f'{args.owner}/{args.slug}',
        'licenses': [{'name': 'other'}],
        'description': ('PRIVATE inference-only Smart Sort evaluation images. '
                        'Mixed third-party public image sources and provisional, unreviewed labels. '
                        'Historical bag-labeled examples are included under Trash; '
                        'unsupported categories are excluded. Review source licenses before sharing.')
    }, indent=2), encoding='utf-8')
    print(f'Packaged {len(selected)} external benchmark images ({dict(counts)}) into {archive}')
    print(f'Archive size: {archive.stat().st_size / (1024*1024):.1f} MiB')
    print('No source benchmark files, training images, or existing results changed.')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-data", help="Training dataset root for prepared/raw mode")
    parser.add_argument("--benchmark-root", type=Path, help="Existing heldout_450 folder with manifest.csv and images/")
    parser.add_argument("--destination", required=True)
    parser.add_argument("--owner", required=True, help="Kaggle username")
    parser.add_argument("--slug", required=True, help="e.g. smart-sort-prepared")
    parser.add_argument("--mode", choices=["prepared", "raw", "benchmark"], default="prepared")
    parser.add_argument("--title", default="Smart Sort Private Training Images")
    parser.add_argument("--init-checkpoint", type=Path,
                        help="Existing .pth and .classes.json to INCLUDE as a private fine-tuning input")
    pack(parser.parse_args())
