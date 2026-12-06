"""Write an honestly PENDING nine-class dashboard. No invented measurements."""
import argparse
import html
from pathlib import Path

from benchmark import CLASSES


def create(out: Path):
    if out.exists():
        raise FileExistsError(f'Dashboard exists; refusing overwrite: {out}')
    classes = ''.join(
        f'<tr><th scope="row">{html.escape(c.replace("_", " ").title())}</th>'
        '<td>50 minimum</td><td>Pending</td><td>Pending</td><td>Pending</td>'
        '<td>Pending</td><td>Pending</td></tr>'
        for c in CLASSES)
    doc = ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
           '<meta name="viewport" content="width=device-width,initial-scale=1">'
           '<title>Smart Sort 450-image evaluation — Pending</title>'
           '<style>body{max-width:1100px;margin:40px auto;font:16px system-ui;padding:15px;color:#172437}'
           'table{border-collapse:collapse;width:100%}th,td{padding:12px;border-bottom:1px solid #ddd;text-align:left}'
           'aside{background:#fff4d2;padding:15px;border-radius:8px}.scroll{overflow-x:auto}</style>'
           '</head><body><h1>Smart Sort — 450-image independent benchmark</h1>'
           '<aside><strong>NOT YET EVALUATED.</strong> No percentages or counts have been invented. '
           'Collect at least 50 independent, human-reviewed photographs per class, '
           'screen training/validation overlap, then run benchmark.py.</aside>'
           '<h2>Per-class correct vs incorrect — pending results</h2>'
           '<p>Once tested, every class will show its image total, correctly classified images, '
           'incorrectly classified images, correct percentage, incorrect percentage, '
           'and material classification accuracy. Disposal routing will be reported separately.</p>'
           '<div class="scroll"><table><thead><tr><th>Material</th><th>Image goal</th>'
           '<th>Material accuracy</th><th>Correct / tested</th><th>Incorrect / tested</th>'
           '<th>Correct %</th><th>Incorrect %</th></tr></thead><tbody>'
           + classes + '</tbody></table></div>'
           '<p>Minimum: 450 images across nine classes. Values remain pending until real inference.</p>'
           '</body></html>')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding='utf-8')
    print('Pending report created:', out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    create(a.output)


if __name__ == '__main__':
    main()
