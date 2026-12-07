"""Recreate 450+ image HTML report from saved measured CSV/JSON, without inference."""
import argparse
from pathlib import Path

from benchmark import report_from_saved, CLASSES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, required=True)
    p.add_argument('--images', type=Path, required=True)
    args = p.parse_args()
    report_from_saved(argparse.Namespace(output=args.results, images=args.images))


if __name__ == '__main__':
    main()
