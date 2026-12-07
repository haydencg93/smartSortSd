"""Download public, PROVISIONAL nine-class Smart Sort benchmark candidates.

Sources: 4w4kt/waste-dataset-image (Hugging Face),
         steveharianto/waste-garbage-management-dataset (Hugging Face),
         nikhilvenkatkumsetty/TrashBox-testandvalid and /TrashBox (GitHub).

The nine folders and an unreviewed manifest are produced locally. No image is
certified independent, correctly classified, or correctly routed by this script.
The benchmark refuses to score the resulting manifest until labels/disposal are
human-reviewed and a train+val near-duplicate index is provided.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import random
import re
import time
from collections import Counter
from pathlib import Path
from urllib.parse import quote, urlencode, urlparse
from urllib.request import Request, urlopen

HF_SPECIAL = '4w4kt/waste-dataset-image'
HF_GARBAGE = 'steveharianto/waste-garbage-management-dataset'
GH_OWNER = 'nikhilvenkatkumsetty'
GH_REPOS = ('TrashBox-testandvalid', 'TrashBox')
CLASSES = ('battery', 'cardboard', 'electronics', 'glass', 'light_bulb',
           'paper', 'plastic_bag', 'plastic_container', 'trash')
HF_MAP = {
    HF_SPECIAL: {
        'battery waste': 'battery', 'e waste': 'electronics',
        'light bulbs': 'light_bulb', 'glass waste': 'glass',
    },
    HF_GARBAGE: {
        'cardboard': 'cardboard', 'paper': 'paper', 'trash': 'trash',
    },
}
INDEX_FIELDS = ('image', 'source_dataset', 'source_split', 'source_index',
                'source_label', 'sha256', 'source_url')
MANIFEST_FIELDS = ('id', 'image', 'expected_material', 'expected_bin',
                   'reviewed', 'reviewer', 'rule_source', 'notes',
                   'source_dataset', 'source_index', 'sha256')
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
ML_ROOT = Path(__file__).resolve().parents[3]


def normalize_label(value: str) -> str:
    return re.sub(r'[^a-z0-9]+', ' ', str(value).strip().lower()).strip()


def trashbox_class(path: str) -> str | None:
    """Only exact plastic-bag/container *subclass* folder paths, not generic plastic."""
    parts = path.replace('\\', '/').split('/')
    if len(parts) < 4 or 'dataset_subfolders' not in parts[0].lower():
        return None
    # Require an explicit PLASTIC parent and BAG/CONTAINER category, not
    # misleading filenames such as 'paper_bag_001.jpg'.
    folder_tokens = [set(re.findall(r'[a-z]+', p.lower())) for p in parts[:-1]]
    has_plastic = any('plastic' in t for t in folder_tokens)
    if not has_plastic:
        return None
    if any(t & {'bags', 'bag'} for t in folder_tokens):
        return 'plastic_bag'
    if any(t & {'containers', 'container'} for t in folder_tokens):
        return 'plastic_container'
    return None


def label_from_feature(feature, label) -> str:
    if isinstance(label, str):
        return normalize_label(label)
    if hasattr(feature, 'int2str'):
        return normalize_label(feature.int2str(int(label)))
    raise ValueError('Cannot map integer image labels: no ClassLabel feature')


def encode_jpeg(image) -> bytes:
    from PIL import Image, ImageOps
    if not isinstance(image, Image.Image):
        if isinstance(image, dict) and image.get('bytes'):
            image = Image.open(io.BytesIO(image['bytes']))
        else:
            raise ValueError(f'Unexpected image representation: {type(image)}')
    clean = ImageOps.exif_transpose(image).convert('RGB')
    if min(clean.size) < 64:
        raise ValueError('Image is too small for meaningful benchmarking')
    output = io.BytesIO()
    clean.save(output, format='JPEG', quality=95, optimize=True)
    return output.getvalue()


def download(url: str, retries: int = 3) -> bytes:
    last = None
    for attempt in range(retries):
        try:
            request = Request(url, headers={'User-Agent': 'SmartSort-Benchmark/1.0',
                       'Accept': 'application/vnd.github+json' if 'api.github.com' in url else '*/*',
                       **({'Authorization': 'Bearer ' + os.environ['HF_TOKEN']}
                          if os.environ.get('HF_TOKEN') and
                          urlparse(url).hostname in {'huggingface.co', 'datasets-server.huggingface.co'}
                          else {})})
            with urlopen(request, timeout=45) as response:
                return response.read()
        except Exception as exc:
            last = exc
            if attempt + 1 < retries:
                time.sleep(1 + attempt)
    raise RuntimeError(f'Download failed for {url}: {last}')


def github_candidates(repo: str, class_name: str) -> list[str]:
    """Single recursive GitHub metadata request; image downloads use raw URLs."""
    api = f'https://api.github.com/repos/{GH_OWNER}/{repo}/git/trees/main?recursive=1'
    doc = json.loads(download(api).decode('utf-8'))
    if doc.get('truncated'):
        raise RuntimeError(f'GitHub file listing truncated for {repo}; cannot select reliably')
    if 'tree' not in doc:
        raise RuntimeError(f'GitHub did not return a tree for {repo}: {list(doc)}')
    paths = []
    for item in doc['tree']:
        if item.get('type') != 'blob':
            continue
        path = item['path']
        if Path(path).suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if trashbox_class(path) == class_name:
            paths.append(path)
    return sorted(paths)


class Collector:
    def __init__(self, root: Path, per_class: int, training_index: Path | None = None):
        from PIL import Image  # ensure pillow is available before creating files
        self.root, self.per_class = root.resolve(), per_class
        self.images = self.root / 'images'
        self.ledger = self.root / 'public_sources.csv'
        self.manifest = self.root / 'manifest.csv'
        self.records: list[dict] = []
        self.sha_set = set()
        self.dhash_set = set()
        self.training_sha = set()
        self.training_dhash = []
        if training_index:
            from benchmark import load_training_index
            for row in load_training_index(training_index):
                self.training_sha.add(row['sha256'])
                if row['dhash']:
                    self.training_dhash.append(int(row['dhash'], 16))
        self.load_existing()

    def load_existing(self):
        if self.manifest.exists():
            raise FileExistsError(f'Benchmark manifest already exists; refusing to alter a reviewed selection: {self.manifest}')
        if self.ledger.exists():
            with self.ledger.open(newline='', encoding='utf-8-sig') as stream:
                reader = csv.DictReader(stream)
                if not set(INDEX_FIELDS) <= set(reader.fieldnames or []):
                    raise ValueError(f'Incomplete source provenance ledger: {self.ledger}')
                self.records = list(reader)
            for row in self.records:
                f = self.images / row['image']
                if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != row['sha256']:
                    raise ValueError(f'Existing downloaded file missing/changed: {f}')
                self.sha_set.add(row['sha256'])
                self.dhash_set.add(self.image_hash(f))
        existing = {p.relative_to(self.images).as_posix() for p in self.images.rglob('*')
                    if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES} if self.images.exists() else set()
        tracked = {row['image'] for row in self.records}
        if existing - tracked:
            raise ValueError('Images exist but lack verified provenance in public_sources.csv: '
                             + str(sorted(existing - tracked)[:3]) + '. Use an empty heldout_450 or import separately.')
        for cls in CLASSES:
            (self.images / cls).mkdir(parents=True, exist_ok=True)

    @staticmethod
    def image_hash(path: Path) -> int:
        from benchmark import image_dhash
        return int(image_dhash(path), 16)

    def counts(self):
        return Counter(r['image'].split('/')[0] for r in self.records)

    def need(self, name):
        return max(0, self.per_class - self.counts()[name])

    def add(self, cls, data: bytes, dataset: str, split: str, index: str,
            original_label: str, source_url: str) -> bool:
        if self.need(cls) <= 0:
            return False
        from PIL import Image
        try:
            with Image.open(io.BytesIO(data)) as im:
                im.verify()
        except Exception:
            return False
        sha = hashlib.sha256(data).hexdigest()
        if sha in self.sha_set or sha in self.training_sha:
            return False
        # dHash on precisely the bytes to be scored. Detect resizing, recompression,
        # and near-identical files, including transformed known training examples.
        from benchmark import image_dhash
        temp = self.root / '_candidate_image.jpg'
        try:
            temp.write_bytes(data)
            dhash = int(image_dhash(temp), 16)
        finally:
            temp.unlink(missing_ok=True)
        if dhash in self.dhash_set:
            return False
        if any((dhash ^ existing).bit_count() <= 4 for existing in self.training_dhash):
            return False
        self.dhash_set.add(dhash)
        self.sha_set.add(sha)
        number = len(self.records) + 1
        rel = f'{cls}/{cls}_{number:05d}_{sha[:8]}.jpg'
        dest = self.images / rel
        if dest.exists():
            raise FileExistsError(f'Refusing to overwrite {dest}')
        dest.write_bytes(data)
        row = dict(image=rel, source_dataset=dataset, source_split=split,
                   source_index=str(index), source_label=original_label,
                   sha256=sha, source_url=source_url)
        fresh = not self.ledger.exists()
        with self.ledger.open('a', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=INDEX_FIELDS)
            if fresh:
                writer.writeheader()
            writer.writerow(row)
        self.records.append(row)
        print(f'  {cls:19} {self.counts()[cls]:2}/{self.per_class} ({dataset}, {split})', flush=True)
        return True

    @staticmethod
    def viewer_label(features, raw):
        """Decode a Dataset Viewer ClassLabel without downloading its image files."""
        if isinstance(raw, str):
            normalized = normalize_label(raw)
            if not normalized.isdecimal():
                # Some viewers render ClassLabel values as '3 glass waste'.
                return re.sub(r'^\d+\s+(?=[a-z])', '', normalized)
            raw = int(normalized)
        label_feature = next((feature for feature in features
                              if feature.get('name') == 'label'), None)
        if not label_feature:
            raise ValueError('Dataset Viewer response has no label feature')
        kind = label_feature.get('type') or {}
        names = kind.get('names')
        if isinstance(names, list) and 0 <= int(raw) < len(names):
            return normalize_label(names[int(raw)])
        if isinstance(names, dict) and str(raw) in names:
            return normalize_label(names[str(raw)])
        raise ValueError('Cannot decode numeric label from Dataset Viewer feature metadata')

    @staticmethod
    def viewer_page(name: str, split: str, offset: int, length: int = 100):
        """Fetch only metadata and image URLs; no 19,762-file HF streaming shuffle."""
        query = urlencode({'dataset': name, 'config': 'default', 'split': split,
                           'offset': offset, 'length': length})
        url = 'https://datasets-server.huggingface.co/rows?' + query
        return json.loads(download(url, retries=2).decode('utf-8'))

    def from_huggingface(self, name, splits):
        """Select images via paginated Dataset Viewer metadata, not load_dataset().

        The old streaming implementation shuffled 1,000 examples BEFORE yielding
        one. On an imagefolder repo, that creates hundreds of HTTP image fetches
        just to start, and can appear frozen. /rows returns metadata for 100
        images per call; only matching class images are subsequently downloaded.
        """
        mapping = HF_MAP[name]
        for split in splits:
            if all(not self.need(cls) for cls in mapping.values()):
                break
            print(f'Querying {name} [{split}] using Dataset Viewer (no HF streaming)...', flush=True)
            try:
                first_page = self.viewer_page(name, split, 0)
            except Exception as exc:
                # A dataset might not expose a test split; preserve progress and
                # proceed to its train split, but never claim the data is complete.
                if split != splits[-1]:
                    print(f'  Split {split} unavailable: {exc}; trying next split', flush=True)
                    continue
                raise RuntimeError(
                    f'Hugging Face Dataset Viewer unavailable for {name} [{split}]. '
                    f'Downloaded files remain safe in {self.root}. Cause: {exc}') from exc
            total = int(first_page.get('num_rows_total') or 0)
            if total <= 0:
                raise RuntimeError(f'Dataset Viewer reported no rows for {name} [{split}]')
            page_size = 100
            offsets = list(range(page_size, total, page_size))
            random.Random(f'smart-sort-{name}-{split}-20261126').shuffle(offsets)
            pages = [(0, first_page)] + [(offset, None) for offset in offsets]
            images_checked = 0
            errors = 0
            for page_no, (offset, cached_page) in enumerate(pages, 1):
                if all(not self.need(cls) for cls in mapping.values()):
                    break
                try:
                    page = cached_page or self.viewer_page(
                        name, split, offset, min(page_size, total - offset))
                except Exception as exc:
                    errors += 1
                    print(f'  Skipping page offset={offset}: {exc}', flush=True)
                    if errors >= 5:
                        raise RuntimeError(
                            f'Too many Dataset Viewer errors for {name}; '
                            f'already downloaded files are preserved. Last: {exc}') from exc
                    continue
                features = page.get('features') or first_page.get('features') or []
                for item in page.get('rows', []):
                    row = item.get('row', {})
                    try:
                        label = self.viewer_label(features, row['label'])
                    except (KeyError, ValueError, TypeError) as exc:
                        raise RuntimeError(f'Invalid label metadata for {name}: {exc}') from exc
                    cls = mapping.get(label)
                    if not cls or not self.need(cls):
                        continue
                    image_info = row.get('image')
                    url = image_info.get('src') if isinstance(image_info, dict) else None
                    if not isinstance(url, str) or not url.startswith('https://'):
                        errors += 1
                        if errors >= 10:
                            raise RuntimeError(f'Too many missing image URLs for {name}')
                        continue
                    # Every accepted photo is downloaded in full and re-encoded,
                    # preserving its dataset/row index for provenance.
                    try:
                        from PIL import Image
                        raw = download(url, retries=2)
                        data = encode_jpeg(Image.open(io.BytesIO(raw)))
                        self.add(cls, data, name, split,
                                 str(item.get('row_idx', offset + images_checked)),
                                 label, url)
                    except (RuntimeError, ValueError, OSError) as exc:
                        errors += 1
                        print(f'  Image download error at {offset}: {exc}', flush=True)
                        if errors >= 10:
                            raise RuntimeError(
                                f'10 download errors from {name}; partial results preserved. '
                                f'Last: {exc}') from exc
                    images_checked += 1
                if page_no % 5 == 0:
                    print(f'  Metadata pages {page_no}/{len(pages)}; accepted: '
                          + ', '.join(f'{c}={self.counts()[c]}/{self.per_class}'
                                      for c in mapping.values()), flush=True)
            print('Current counts:', dict(self.counts()), flush=True)

    def from_trashbox(self):
        rng = random.Random(20261126)
        for repo in GH_REPOS:
            if not (self.need('plastic_bag') or self.need('plastic_container')):
                return
            for cls in ('plastic_bag', 'plastic_container'):
                if not self.need(cls):
                    continue
                print(f'Finding {cls} in GitHub {repo}...', flush=True)
                files = github_candidates(repo, cls)
                if not files:
                    print(f'  No verified subclass folder paths found for {cls} in {repo}')
                    continue
                rng.shuffle(files)
                print(f'  {len(files)} candidate subclass images found')
                for path in files:
                    if not self.need(cls):
                        break
                    url = f'https://raw.githubusercontent.com/{GH_OWNER}/{repo}/main/{quote(path, safe="/")}'
                    try:
                        raw = download(url, retries=2)
                        if raw.startswith(b'version https://git-lfs.github.com/spec/v1'):
                            print('Git LFS pointer encountered, skipping', path)
                            continue
                        from PIL import Image
                        data = encode_jpeg(Image.open(io.BytesIO(raw)))
                        self.add(cls, data, f'github.com/{GH_OWNER}/{repo}',
                                 'testandvalid' if 'testandvalid' in repo.lower() else 'train',
                                 path, 'Plastic Bags' if cls == 'plastic_bag' else 'Plastic Containers', url)
                    except (RuntimeError, ValueError, OSError) as exc:
                        print(f'  skipping {path}: {exc}')

    def finish(self):
        counts = self.counts()
        missing = {cls: self.per_class - counts[cls] for cls in CLASSES if counts[cls] < self.per_class}
        print('Final downloaded candidate counts:')
        for cls in CLASSES:
            print(f'  {cls:19}: {counts[cls]} / {self.per_class}')
        if missing:
            raise RuntimeError(f'NOT READY for the benchmark: missing classes {missing}. '
                               'Existing candidate images and provenance were preserved; rerun after checking source downloads.')
        if self.manifest.exists():
            raise FileExistsError(f'Not overwriting manifest: {self.manifest}')
        with self.manifest.open('x', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            for n, row in enumerate(sorted(self.records, key=lambda r: (r['image'].split('/')[0], r['image'])), 1):
                writer.writerow(dict(id=f'T{n:04d}', image=row['image'],
                    expected_material=row['image'].split('/')[0], expected_bin='', reviewed='pending',
                    reviewer='', rule_source='', notes='PUBLIC DATASET CANDIDATE: verify image contents, material, and Iowa campus route',
                    source_dataset=row['source_dataset'], source_index=f"{row['source_split']}:{row['source_index']}",
                    sha256=row['sha256']))
        print(f'CREATED: {self.manifest} ({len(self.records)} rows). Every row requires manual review.')
        print('IMPORTANT: Benchmark.py will refuse to score automatically labeled or overlapping images.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ML_ROOT / 'data' / 'benchmarks' / 'smart_sort_450' / 'heldout_450',
                        help='Root for images/, manifest.csv and public_sources.csv')
    parser.add_argument('--per-class', type=int, default=50)
    parser.add_argument('--training-index', type=Path,
                        help='Optional existing training_hash_index.csv to exclude training overlap while downloading')
    args = parser.parse_args(argv)
    if args.per_class < 50:
        parser.error('At least 50 images per class are required')
    collector = Collector(args.out, args.per_class, args.training_index)
    print('Resuming any downloaded images from', collector.ledger, flush=True)
    try:
        collector.from_huggingface(HF_SPECIAL, ('test', 'train'))
        collector.from_huggingface(HF_GARBAGE, ('train',))
        collector.from_trashbox()
        collector.finish()
    except KeyboardInterrupt:
        print('\nStopped by Ctrl+C. Existing images and public_sources.csv are preserved.', flush=True)
        return 130
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
