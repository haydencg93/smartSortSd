"""Add NON-AUTHORITATIVE UIowa disposal suggestions for human review.

Never changes expected_bin, reviewed, reviewer, rule_source, or notes.
Does not convert a provisional suggestion into item-level verified ground truth.
"""
import argparse
import csv
from pathlib import Path

from benchmark import load_policy, DEFAULT_RULES


def add_suggestions(manifest: Path, rules: Path):
    if not manifest.is_file():
        raise ValueError(f'Missing manifest: {manifest}')
    suggested = load_policy(rules)
    with manifest.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        rows = list(reader)
    if not {'expected_material', 'expected_bin', 'reviewed'} <= set(fields):
        raise ValueError('Manifest lacks essential review columns')
    for row in rows:
        label = row['expected_material'].strip().lower()
        if label not in suggested:
            raise ValueError(f'Unknown material: {label}')
        row['suggested_bin_DO_NOT_COPY_BLINDLY'] = suggested[label]
    fields = list(fields)
    column = 'suggested_bin_DO_NOT_COPY_BLINDLY'
    if column not in fields:
        fields.append(column)
    output = manifest.with_name(manifest.stem + '_suggestions.csv')
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite existing suggestions: {output}')
    with output.open('x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print('Review-only suggestions saved:', output)
    print('The ORIGINAL manifest was not changed. Item-level eligibility requires human review.')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True, type=Path)
    p.add_argument('--rules', type=Path, default=DEFAULT_RULES)
    args = p.parse_args(argv)
    add_suggestions(args.manifest, args.rules)


if __name__ == '__main__':
    main()
