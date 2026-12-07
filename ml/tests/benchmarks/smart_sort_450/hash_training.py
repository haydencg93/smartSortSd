"""Read-only training/validation SHA256 + dHash index for independent benchmark screening."""
import argparse
import csv
from pathlib import Path

from benchmark import IMAGE_EXTS, image_dhash, sha256_file


def build(train: Path, val: Path, output: Path):
    if output.exists():
        raise FileExistsError(f'Output already exists; refusing overwrite: {output}')
    for path in (train, val):
        if not path.is_dir():
            raise ValueError(f'Missing training/validation root: {path}')
    entries = []
    for split, folder in [('train', train), ('val', val)]:
        for img in sorted(folder.rglob('*')):
            if img.is_file() and img.suffix.lower() in IMAGE_EXTS:
                entries.append({'sha256': sha256_file(img), 'dhash': image_dhash(img),
                                'relative_path': f'{split}/{img.relative_to(folder).as_posix()}'})
                if len(entries) % 1000 == 0:
                    print('Indexed', len(entries), 'training/validation images', flush=True)
    if not entries:
        raise ValueError('No training images were found')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=('sha256','dhash','relative_path'))
        writer.writeheader()
        writer.writerows(entries)
    print(f'Indexed {len(entries)} images; saved {output}')
    print('Exact overlap and low-Hamming dHash near-duplicates can now be screened.')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train', type=Path, required=True)
    p.add_argument('--val', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(argv)
    build(args.train, args.val, args.output)


if __name__ == '__main__':
    main()
