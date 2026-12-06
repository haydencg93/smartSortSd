"""Create a nine-class, >=450-image manifest from INDEPENDENT, curated image folders.

Legacy filename retained for convenience: this does NOT download NeoAivara.
NeoAivara's original six labels cannot directly benchmark nine Smart Sort classes.
No image is marked human-reviewed automatically. Source photos are never modified.
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

from benchmark import CLASSES, HEADERS, IMAGE_EXTS, sha256_file


def prepare(images: Path, manifest: Path, source_dataset: str, min_per_class=50):
    if manifest.exists():
        raise FileExistsError(f'Manifest already exists; refusing to overwrite manual review: {manifest}')
    if not images.is_dir():
        raise ValueError(f'Missing images root: {images}')
    if not source_dataset.strip() or source_dataset.strip().lower() in ('unknown','pending','auto'):
        raise ValueError('Specify a truthful independent source name, e.g. independent_camera_2026')
    counts = Counter()
    rows = []
    for cls in CLASSES:
        folder = images / cls
        if not folder.is_dir():
            raise ValueError(f'Missing material folder: {folder}')
        for image in sorted(folder.rglob('*')):
            if not image.is_file() or image.suffix.lower() not in IMAGE_EXTS:
                continue
            rel = image.relative_to(images).as_posix()
            rows.append(dict(id=f'T{len(rows)+1:04d}', image=rel, expected_material=cls,
                expected_bin='', reviewed='pending', reviewer='', rule_source='', notes='',
                source_dataset=source_dataset, source_index=rel, sha256=sha256_file(image)))
            counts[cls] += 1
    short = {c: counts[c] for c in CLASSES if counts[c] < min_per_class}
    if short:
        raise ValueError(f'Not enough images (minimum {min_per_class} per class): {short}; nothing written')
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=HEADERS)
        writer.writeheader()
        writer.writerows(rows)
    print('Created review-required manifest:', manifest)
    print('Class counts:', dict(counts))
    print('Review EVERY image and manually set expected_bin, reviewed=yes, reviewer, rule_source, notes.')
    print('No disposal labels have been guessed or certified.')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images', required=True, type=Path, help='image root with 9 named material folders')
    p.add_argument('--manifest', required=True, type=Path)
    p.add_argument('--source-dataset', required=True, help='Actual image source; not necessarily its folder name')
    p.add_argument('--min-per-class', type=int, default=50)
    args = p.parse_args(argv)
    if args.min_per_class < 50:
        p.error('Benchmark requires 50 images per class minimum')
    prepare(args.images, args.manifest, args.source_dataset, args.min_per_class)


if __name__ == '__main__':
    main()
