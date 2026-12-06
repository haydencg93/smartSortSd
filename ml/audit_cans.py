"""Read-only count of Litterati can crops and their copies in the prepared data.

Run from the repository root:  python ml/audit_cans.py
Writes can_audit.csv in the current folder. Changes nothing else.
"""
import argparse, csv, json, sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from setup_data import (_annotation_key, _annotation_tag_values, _compact_tag,
                        _matches_any, _fingerprint, extract_crop, locate_image)

MATERIALS = {'aluminum', 'aluminium', 'metal'}


def can_crops(source, stats):
    for ann_file in sorted(source.rglob('ann/*.json')):
        ann = json.loads(ann_file.read_text(encoding='utf-8-sig'))
        objects = [o for o in ann.get('objects', []) if isinstance(o, dict)]
        for obj in objects:
            sets = [obj.get('tags', []), obj.get('attributes', {})]
            if len(objects) == 1:
                sets.append(ann.get('tags', []))
            for tags in map(_annotation_tag_values, sets):
                material = _compact_tag(tags.get('material'))
                if _compact_tag(tags.get('object')) == 'can' and material in MATERIALS | {''}:
                    break
            else:
                continue
            group = 'metal' if material == 'metal' else 'aluminum' if material else 'no_material'
            stats[group, 'annotations'] += 1
            image = locate_image(source, ann_file.name[:-5], ann_file.parent.parent)
            points = (obj.get('points') or {}).get('exterior') or []
            try:
                xs, ys = [p[0] for p in points], [p[1] for p in points]
                crop = extract_crop(image, (min(xs), min(ys), max(xs), max(ys))) if image else None
            except (ValueError, TypeError, OSError):
                crop = None
            if crop is None:
                stats[group, 'unusable'] += 1
                continue
            yield group, _annotation_key(ann_file), image.name, crop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-data', type=Path, default=Path('ml/raw_data'))
    args = parser.parse_args()
    source = args.raw_data / 'sources' / 'Litterati Collection and Labeling Data'
    manifest = args.raw_data / 'source_manifest.json'
    if not source.is_dir() or not manifest.is_file():
        sys.exit(f'Missing {source} or {manifest}')

    prepared = defaultdict(list)
    for row in json.loads(manifest.read_text(encoding='utf-8-sig'))['records']:
        if row['source'].startswith('Litterati'):
            prepared[_annotation_key(row['annotation'])].append(row)

    stats, seen, rows = Counter(), defaultdict(list), []
    for group, key, photo, crop in can_crops(source, stats):
        if _matches_any(crop, seen[group]):
            stats[group, 'duplicates'] += 1
            continue
        seen[group].append(_fingerprint(crop))
        stats[group, 'usable'] += 1
        matches = []
        for row in prepared[key]:
            path = args.raw_data / row['split'] / row['label'] / row['file']
            if not path.is_file():
                stats[group, 'missing_prepared_files'] += 1
                continue
            with Image.open(path) as image:
                if _matches_any(image, [_fingerprint(crop)]):
                    matches.append(row)
        for row in matches or [{}]:
            rows.append([group, photo, row.get('label', 'not found'),
                         row.get('split', ''), row.get('file', '')])
        stats[group, 'found_in_' + (matches[0]['label'] if matches else 'nowhere')] += 1
        stats[group, 'photo:' + photo] += 1

    with open('can_audit.csv', 'w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['material', 'photo', 'current_label', 'split', 'prepared_file'])
        writer.writerows(rows)
    for group in ('aluminum', 'metal', 'no_material'):
        print(f'\n{group} + can')
        for (g, name), count in sorted(stats.items()):
            if g == group and not name.startswith('photo:'):
                print(f'  {name}: {count}')
        photos = sum(g == group and name.startswith('photo:') for g, name in stats)
        print(f'  original_photos: {photos}')
    print('\nWrote can_audit.csv')


if __name__ == '__main__':
    main()
