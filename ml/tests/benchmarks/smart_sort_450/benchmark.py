"""Independent Smart Sort nine-class (>=50/class, >=450 total) image benchmark.

Do not use the training or validation images as the independent benchmark.
Ground truth MUST be item-verified by a human; material-only disposal guesses are not accepted.
This script never changes the model, dataset, or rules.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import io
import json
import math
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

CLASSES = ('battery', 'cardboard', 'electronics', 'glass', 'light_bulb', 'paper',
           'plastic_bag', 'plastic_container', 'trash')
DISPOSALS = ('recycling', 'landfill', 'special_disposal', 'manual_review')
STATUSES = ('Passed (Fully)', 'Passed (w/ Concern)', 'Failed', 'Ignored')
COLORS = {'Passed (Fully)': '#16833a', 'Passed (w/ Concern)': '#2563eb',
          'Failed': '#dc2626', 'Ignored': '#9ca3af'}
HEADERS = ('id', 'image', 'expected_material', 'expected_bin', 'reviewed',
           'reviewer', 'rule_source', 'notes', 'source_dataset', 'source_index', 'sha256')
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
ML_DIR = Path(__file__).resolve().parents[3]
DEFAULT_CHECKPOINT = ML_DIR / 'artifacts' / 'models' / 'mobilenetv2_combined' / 'smart_sort_mobilenetv2_combined.pth'
DEFAULT_RULES = ML_DIR / 'config' / 'rules' / 'uiowa.json'
# Known in-training sources. A dataset with another name can still overlap!
TRAINED_SOURCE_NAMES = {'dataset-resized', 'trashnet', 'trashnet++', 'litterati',
                        'clickdata', 'click trash', 'bangladeshiewaste', 'dwsd'}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def image_dhash(path: Path) -> str:
    """64-bit difference hash; a warning signal, NOT proof of identical photos."""
    from PIL import Image, ImageOps
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert('L').resize((9, 8))
        pixels = image.load()
        value = 0
        for y in range(8):
            for x in range(8):
                value = (value << 1) | int(pixels[x, y] > pixels[x + 1, y])
    return f'{value:016x}'


def load_policy(path: Path, location: str = 'uiowa') -> dict[str, str]:
    if not path.is_file():
        raise ValueError(f'Missing UIowa policy JSON: {path}')
    doc = json.loads(path.read_text(encoding='utf-8-sig'))
    if doc.get('schema_version') != 1:
        raise ValueError('Unsupported policy schema version')
    rules = doc.get('locations', {}).get(location, {}).get('rules', {})
    if not isinstance(rules, dict) or not rules:
        raise ValueError(f'No rules found for {location!r}')
    selected = {}
    for label in CLASSES:
        item = rules.get(label)
        if not isinstance(item, dict) or item.get('disposal') not in DISPOSALS:
            raise ValueError(f'Missing/invalid UIowa disposal rule for {label}')
        selected[label] = item['disposal']
    return selected


def load_checkpoint_classes(checkpoint_path: Path, state_dict=None) -> list[str]:
    sidecar = checkpoint_path.with_suffix('.classes.json')
    if not sidecar.is_file():
        raise ValueError(f'Nine-class checkpoint requires class sidecar: {sidecar}')
    raw = json.loads(sidecar.read_text(encoding='utf-8-sig'))
    classes = raw.get('classes') if isinstance(raw, dict) else raw
    if not isinstance(classes, list) or classes != list(CLASSES):
        raise ValueError(f'Checkpoint class order must match all 9 Smart Sort classes: {classes!r}')
    if state_dict is not None:
        tensor = state_dict.get('classifier.1.weight')
        if tensor is None or tuple(tensor.shape) != (9, 1280):
            raise ValueError('Checkpoint classifier does not have MobileNetV2 nine-class shape')
    return classes


def load_training_index(path: Path) -> list[dict]:
    """Read hash_training.py CSV or a legacy text file of one SHA256 per line."""
    if not path or not path.is_file():
        raise ValueError('Training+validation hash index is required. Run hash_training.py first.')
    records = []
    if path.suffix.lower() == '.csv':
        with path.open(newline='', encoding='utf-8-sig') as stream:
            reader = csv.DictReader(stream)
            if not {'sha256', 'dhash', 'relative_path'} <= set(reader.fieldnames or []):
                raise ValueError('Training index CSV needs sha256,dhash,relative_path')
            for row in reader:
                s = row['sha256'].strip().lower()
                d = row['dhash'].strip().lower()
                if len(s) != 64 or any(x not in '0123456789abcdef' for x in s):
                    raise ValueError('Malformed training SHA256 in index')
                if len(d) != 16 or any(x not in '0123456789abcdef' for x in d):
                    raise ValueError('Malformed training dHash in index')
                records.append({'sha256': s, 'dhash': d, 'path': row['relative_path']})
    else:
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            s = line.strip().split(',')[0].lower()
            if not s:
                continue
            if len(s) != 64 or any(x not in '0123456789abcdef' for x in s):
                raise ValueError('Malformed hash index line')
            records.append({'sha256': s, 'dhash': '', 'path': ''})
    if not records:
        raise ValueError(f'Training index is empty: {path}')
    return records


def read_manifest(path: Path, images: Path, training_index, min_per_class=50,
                  min_total=450, near_duplicate_hamming=4) -> list[dict]:
    """Fail closed: every selected image is human-reviewed and training-independent."""
    from PIL import Image
    if not path.is_file():
        raise ValueError(f'Missing manifest {path}; run prepare_neoavara.py and review every row')
    if not images.is_dir():
        raise ValueError(f'Missing benchmark image root: {images}')
    if not 0 <= near_duplicate_hamming <= 64:
        raise ValueError('near_duplicate_hamming must be in [0,64]')
    if training_index is None:
        raise ValueError('A training+validation hash index is mandatory')
    with path.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        if not set(HEADERS) <= set(reader.fieldnames or []):
            raise ValueError('Missing manifest columns: ' + ', '.join(sorted(set(HEADERS) - set(reader.fieldnames or []))))
        rows = list(reader)
    counts = Counter()
    seen_ids, seen_sha = set(), set()
    root = images.resolve()
    training_sha = {r['sha256'] for r in training_index}
    training_dhash = [(int(r['dhash'], 16), r.get('path', '')) for r in training_index if r['dhash']]
    for index, row in enumerate(rows, 1):
        tag = f'Row {index}'
        image_name = str(row['image']).strip()
        rel = Path(image_name)
        if not image_name or rel.is_absolute() or '..' in rel.parts:
            raise ValueError(f'{tag}: unsafe image path: {image_name!r}')
        photo = (root / rel).resolve()
        if not photo.is_relative_to(root) or not photo.is_file() or photo.suffix.lower() not in IMAGE_EXTS:
            raise ValueError(f'{tag}: missing/unsupported image or path escapes image root: {image_name}')
        if not row['id'].strip() or row['id'] in seen_ids:
            raise ValueError(f'{tag}: empty or duplicate ID')
        seen_ids.add(row['id'])
        label = row['expected_material'].strip().lower()
        if label not in CLASSES:
            raise ValueError(f'{tag}: unknown material {label!r}')
        counts[label] += 1
        route = row['expected_bin'].strip().lower()
        if route not in DISPOSALS:
            raise ValueError(f'{tag}: expected_bin must be a manually reviewed UIowa disposal decision')
        if row['reviewed'].strip().lower() not in ('yes', 'true', '1'):
            raise ValueError(f'{tag}: not independently human-reviewed; auto/provisional labels are not allowed')
        for required in ('reviewer', 'rule_source', 'notes', 'source_dataset'):
            val = row[required].strip()
            if not val or val.lower() in ('auto', 'unknown', 'unverified', 'pending', 'n/a', 'none', 'tbd'):
                raise ValueError(f'{tag}: {required} must be verified and nonempty')
        origin = row['source_dataset'].strip().lower()
        if any(term in origin for term in TRAINED_SOURCE_NAMES):
            raise ValueError(f'{tag}: source_dataset {origin!r} matches an existing Smart Sort training source')
        try:
            with Image.open(photo) as im:
                im.verify()
        except Exception as exc:
            raise ValueError(f'{tag}: invalid image {photo}: {exc}') from exc
        sha = sha256_file(photo)
        if row['sha256'].strip().lower() != sha:
            raise ValueError(f'{tag}: file hash differs from reviewed manifest: {image_name}')
        if sha in seen_sha:
            raise ValueError(f'{tag}: duplicate benchmark image: {image_name}')
        if sha in training_sha:
            raise ValueError(f'{tag}: exact image overlap with training/validation: {image_name}')
        seen_sha.add(sha)
        dhash = int(image_dhash(photo), 16)
        for known_hash, known_path in training_dhash:
            if (dhash ^ known_hash).bit_count() <= near_duplicate_hamming:
                raise ValueError(f'{tag}: possible training/validation near-duplicate: {image_name} vs {known_path}; inspect manually')
        row['expected_material'] = label
        row['expected_bin'] = route
        row['image'] = rel.as_posix()
    missing = {name: min_per_class - counts[name] for name in CLASSES if counts[name] < min_per_class}
    if missing:
        raise ValueError(f'Need at least {min_per_class} independently reviewed images per class. Missing: {missing}')
    if len(rows) < min_total:
        raise ValueError(f'Need at least {min_total} total images; found {len(rows)}')
    return rows


def decide(pred, expected, pred_bin, expected_bin, confidence, elapsed_ms,
           limit_ms=2500, threshold=.75):
    if pred != expected or pred_bin != expected_bin:
        return ('Failed', 'Incorrect material' if pred != expected else 'Incorrect UIowa disposal decision')
    concerns = []
    if confidence < threshold:
        concerns.append('Confidence below 75%')
    if elapsed_ms > limit_ms:
        concerns.append('Processing over 2.5 seconds')
    return ('Passed (w/ Concern)', '; '.join(concerns)) if concerns else ('Passed (Fully)', '')


def per_class_breakdown(rows: list[dict]) -> dict[str, dict]:
    """Counts and percentages for each ACTUAL class, never inferred from model confidence.

    Material accuracy among actual examples is the same as per-class recall.
    A wrong material, missing prediction, or inference ERROR counts as incorrect.
    Routing and joint correctness are tracked separately from material correctness.
    """
    by_actual = {label: [] for label in CLASSES}
    predicted_counts = Counter()
    for row in rows:
        label = row['expected_material']
        if label not in by_actual:
            raise ValueError(f'Unknown expected material in results: {label!r}')
        by_actual[label].append(row)
        predicted_counts[row['predicted_material']] += 1

    per_class = {}
    for label in CLASSES:
        group = by_actual[label]
        support = len(group)
        material_correct = sum(row['predicted_material'] == label for row in group)
        routing_correct = sum(row['predicted_bin'] == row['expected_bin'] for row in group)
        both_correct = sum(row['predicted_material'] == label and
                           row['predicted_bin'] == row['expected_bin'] for row in group)
        accuracy = material_correct / support if support else 0.0
        precision = material_correct / predicted_counts[label] if predicted_counts[label] else 0.0
        f1 = 2 * precision * accuracy / (precision + accuracy) if precision + accuracy else 0.0
        per_class[label] = {
            'support': support,
            'correct': material_correct,
            'incorrect': support - material_correct,
            'accuracy': accuracy,
            'correct_percentage': accuracy * 100.0,
            'incorrect_percentage': (1.0 - accuracy) * 100.0 if support else 0.0,
            'precision': precision,
            'recall': accuracy,
            'f1': f1,
            'routing_correct': routing_correct,
            'routing_incorrect': support - routing_correct,
            'routing_accuracy': routing_correct / support if support else 0.0,
            'both_correct': both_correct,
            'both_incorrect': support - both_correct,
            'both_accuracy': both_correct / support if support else 0.0,
        }
    return per_class


def summarize(rows: list[dict], policy: dict, checkpoint: str, device: str) -> dict:
    n = len(rows)
    if not n:
        raise ValueError('No benchmark rows')
    per_class = per_class_breakdown(rows)
    matrix = {e: {p: 0 for p in CLASSES} for e in CLASSES}
    for r in rows:
        if r['predicted_material'] in CLASSES:
            matrix[r['expected_material']][r['predicted_material']] += 1
    status_counts = Counter(r['status'] for r in rows)
    return {
        'schema_version': 3, 'benchmark': 'independent_9class_50_each', 'total': n,
        'per_class': per_class, 'confusion_matrix': matrix,
        'material_accuracy': sum(x['correct'] for x in per_class.values()) / n,
        'macro_f1': statistics.mean(x['f1'] for x in per_class.values()),
        'uiowa_disposal_accuracy': sum(x['routing_correct'] for x in per_class.values()) / n,
        'both_correct_accuracy': sum(x['both_correct'] for x in per_class.values()) / n,
        'below_50pct_confidence_rate': sum(float(r['confidence']) < .5 for r in rows) / n,
        'average_ms': statistics.mean(float(r['elapsed_ms']) for r in rows),
        'status_counts': dict(status_counts), 'checkpoint': checkpoint, 'device': device,
        'classes': list(CLASSES), 'location': 'uiowa', 'policy': policy,
        'created': datetime.now(timezone.utc).isoformat(),
        'ground_truth': 'human-reviewed item-level material and UIowa disposal decisions',
        'caveat': ('SHA256 and dHash checks are useful screening tools, not proof that the photos '
                   'or objects are independent of the training sources. Review source provenance.'),
    }


def write_per_class_csv(per_class: dict, path: Path) -> None:
    """Machine-readable class totals for audit and spreadsheets; no invented scores."""
    fields = ('class', 'images_tested', 'material_correct', 'material_incorrect',
              'material_accuracy', 'correct_percentage', 'incorrect_percentage',
              'routing_correct', 'routing_incorrect', 'routing_accuracy',
              'both_correct', 'both_incorrect', 'both_accuracy', 'precision', 'recall', 'f1')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for label in CLASSES:
            m = per_class[label]
            writer.writerow({
                'class': label, 'images_tested': m['support'],
                'material_correct': m['correct'], 'material_incorrect': m['incorrect'],
                'material_accuracy': m['accuracy'],
                'correct_percentage': m['correct_percentage'],
                'incorrect_percentage': m['incorrect_percentage'],
                'routing_correct': m['routing_correct'],
                'routing_incorrect': m['routing_incorrect'],
                'routing_accuracy': m['routing_accuracy'],
                'both_correct': m['both_correct'], 'both_incorrect': m['both_incorrect'],
                'both_accuracy': m['both_accuracy'],
                'precision': m['precision'], 'recall': m['recall'], 'f1': m['f1']})


def _image_preview(image_path: Path) -> str:
    from PIL import Image, ImageOps
    try:
        with Image.open(image_path) as img:
            out = ImageOps.exif_transpose(img).convert('RGB')
            out.thumbnail((150, 110))
            buf = io.BytesIO()
            out.save(buf, format='JPEG', quality=72)
            return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')
    except Exception:
        return ''


def render_report(rows: list[dict], summary: dict, image_root: Path, output: Path) -> None:
    """Interactive self-contained HTML: explicit correct/incorrect counts per class."""
    def esc(value):
        return html.escape(str(value), quote=True)

    n = len(rows)
    counts = Counter(r['status'] for r in rows)
    breakdown = per_class_breakdown(rows)
    # Guard against mismatched CSV and JSON, including old saved summary.json files.
    stored = summary.get('per_class', {})
    for label in CLASSES:
        previous = stored.get(label, {})
        for field in ('support', 'correct'):
            if field in previous and previous[field] != breakdown[label][field]:
                raise ValueError(f'Saved summary and result CSV disagree: {label} {field}')

    stat = [('Material accuracy', f"{summary['material_accuracy']:.2%}"),
            ('Macro-F1', f"{summary['macro_f1']:.3f}"),
            ('UIowa routing accuracy', f"{summary['uiowa_disposal_accuracy']:.2%}"),
            ('Both correct', f"{summary['both_correct_accuracy']:.2%}"),
            ('Average model latency', f"{summary['average_ms']:.1f} ms"),
            ('Images tested', str(n))]
    cards = ''.join(f'<div class="card"><small>{esc(key)}</small><strong>{esc(val)}</strong></div>' for key,val in stat)
    cards += ''.join(f'<div class="card"><small>{esc(key)}</small><strong>{counts[key]}</strong></div>' for key in STATUSES)

    class_cards = []
    class_rows = []
    for label in CLASSES:
        m = breakdown[label]
        support = m['support']
        correct, incorrect = m['correct'], m['incorrect']
        ok_pct = m['correct_percentage']
        bad_pct = m['incorrect_percentage']
        display = label.replace('_', ' ').title()
        class_cards.append(f"""<article class="classcard" data-class="{esc(label)}">
          <h3>{esc(display)}</h3>
          <div class="classacc"><strong>{m['accuracy']:.1%}</strong><span>material accuracy</span></div>
          <p><strong>{correct} / {support}</strong> correct &nbsp;·&nbsp; <strong>{incorrect} / {support}</strong> incorrect</p>
          <div class="resultbar" role="img" aria-label="{esc(display)}: {correct} of {support} correct ({ok_pct:.1f} percent), {incorrect} incorrect ({bad_pct:.1f} percent)">
            <span class="goodbar" style="width:{ok_pct:.6f}%"></span><span class="badbar" style="width:{bad_pct:.6f}%"></span>
          </div>
          <div class="barlabels"><span>Correct: {ok_pct:.1f}%</span><span>Incorrect: {bad_pct:.1f}%</span></div>
          <p class="smallstats">UIowa routing: {m['routing_accuracy']:.1%} &nbsp;·&nbsp; Material + routing: {m['both_accuracy']:.1%}</p>
        </article>""")
        class_rows.append(f'<tr><th scope="row">{esc(display)}</th><td>{support}</td>'
                          f'<td>{correct} / {support}</td><td>{incorrect} / {support}</td>'
                          f'<td>{ok_pct:.1f}%</td><td>{bad_pct:.1f}%</td>'
                          f'<td><strong>{m["accuracy"]:.1%}</strong></td>'
                          f'<td>{m["routing_correct"]} / {support} ({m["routing_accuracy"]:.1%})</td>'
                          f'<td>{m["both_correct"]} / {support} ({m["both_accuracy"]:.1%})</td>'
                          f'<td>{m["precision"]:.1%}</td><td>{m["f1"]:.1%}</td></tr>')

    confusion = '<tr><th>Actual \\ Predicted</th>' + ''.join(f'<th>{esc(c)}</th>' for c in CLASSES) + '</tr>'
    for actual in CLASSES:
        confusion += '<tr><th>' + esc(actual) + '</th>' + ''.join(
            f'<td class="{"hit" if actual==p else ""}">{summary["confusion_matrix"][actual][p]}</td>' for p in CLASSES) + '</tr>'
    table_rows = []
    for r in rows:
        preview = _image_preview((image_root / r['image']).resolve())
        img = f'<img loading="lazy" alt="image {esc(r["id"])}" src="{preview}">' if preview else 'Unavailable'
        table_rows.append(f'<tr data-material="{esc(r["expected_material"])}" data-status="{esc(r["status"])}">'
            f'<td>{esc(r["id"])}</td><td>{img}<small>{esc(r["image"])}</small></td>'
            f'<td>{esc(r["expected_material"])}</td><td>{esc(r["predicted_material"])}</td>'
            f'<td>{esc(r["expected_bin"])}</td><td>{esc(r["predicted_bin"])}</td>'
            f'<td>{float(r["confidence"]):.1%}</td><td>{float(r["elapsed_ms"]):.1f}</td>'
            f'<td>{esc(r["status"])}<small>{esc(r.get("reason", ""))}</small></td></tr>')
    class_options = ''.join(f'<option value="{esc(c)}">{esc(c.replace("_", " ").title())}</option>' for c in CLASSES)
    status_options = ''.join(f'<option>{esc(s)}</option>' for s in STATUSES)
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Smart Sort — {n} image independent benchmark</title>
<style>body{{font:15px system-ui;background:#f4f7fb;color:#172437;margin:25px auto;max-width:1550px;padding:0 18px}}
.card,section,.classcard{{background:white;padding:17px;border-radius:12px;box-shadow:0 2px 9px #0001}}
.stats{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin:20px 0}}
.card small{{display:block;color:#637084}}.card strong{{font-size:25px}}section{{margin:16px 0}}
.tablewrap{{overflow:auto;max-height:800px}}table{{border-collapse:collapse;width:100%;font-size:13px}}
th,td{{text-align:left;padding:7px;border:1px solid #e1e5ed;vertical-align:top}}
th{{background:#e8eef7;position:sticky;top:0}}.hit{{background:#e5f4ea}}
img{{width:105px;max-height:85px;object-fit:contain}}td small{{display:block;color:#637084;word-break:break-all}}
select,input{{padding:9px;margin:5px}}.note{{border-left:4px solid #ad7d1e;padding:12px;background:#fff7dc}}.scroll{{overflow-x:auto}}
.classgrid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(275px,1fr));gap:14px;margin:16px 0}}
.classcard h3{{margin:0 0 10px;font-size:18px}}.classacc{{display:flex;gap:10px;align-items:baseline}}
.classacc strong{{font-size:30px}}.classacc span{{font-size:13px;color:#526173}}
.classcard p{{margin:10px 0}}.classcard .smallstats{{font-size:12px;color:#526173}}
.resultbar{{height:16px;display:flex;overflow:hidden;border-radius:7px;background:#e4e9f0}}
.goodbar{{background:#16833a;height:100%}}.badbar{{background:#dc2626;height:100%}}
.barlabels{{display:flex;justify-content:space-between;gap:8px;font-size:13px;font-weight:600;margin-top:7px}}
.barlabels span:first-child{{color:#137034}}.barlabels span:last-child{{color:#af2323}}
@media(max-width:650px){{.stats{{grid-template-columns:repeat(2,minmax(0,1fr))}}}}</style></head><body>
<h1>Smart Sort — Independent {n}-image benchmark</h1><p>All nine classes, minimum 50 independently reviewed images per class. Model: {esc(summary['checkpoint'])}. Device: {esc(summary['device'])}.</p>
<div class="stats">{cards}</div><p class="note">{esc(summary['ground_truth'])}. {esc(summary['caveat'])} Evaluation is separate from the Kaggle train/validation score. Confidence is a softmax value, not a calibrated probability of correctness.</p>
<section id="per-class"><h2>Accuracy and correct vs incorrect — every class</h2>
<p>Each percentage is out of <strong>all test photos whose reviewed material is that class</strong> (normally 50; more are allowed). <strong>Correct</strong> means the predicted MATERIAL matches the reviewed label; <strong>incorrect</strong> includes wrong predictions and inference errors. Material accuracy equals per-class recall. UIowa routing accuracy and joint material-and-routing accuracy are shown separately.</p>
<div class="classgrid">{''.join(class_cards)}</div>
<h3>Exact per-class totals</h3><div class="scroll"><table id="per-class-table"><thead><tr><th>Material</th><th>Images tested</th><th>Correct materials</th><th>Incorrect materials</th><th>Correct %</th><th>Incorrect %</th><th>Material accuracy / recall</th><th>Correct disposal routing</th><th>Both material + routing correct</th><th>Precision</th><th>F1</th></tr></thead><tbody>{''.join(class_rows)}</tbody></table></div></section>
<section><h2>Material confusion matrix</h2><div class="scroll"><table>{confusion}</table></div></section>
<section><h2>Individual image tests</h2><label>Material <select id="material"><option value="all">All</option>{class_options}</select></label>
<label>Outcome <select id="status"><option value="all">All</option>{status_options}</select></label><label>Search <input id="search" placeholder="ID, material, file name"></label>
<p id="shown" aria-live="polite"></p><div class="tablewrap"><table><thead><tr><th>ID</th><th>Photo</th><th>Expected material</th><th>Predicted material</th><th>Reviewed disposal</th><th>Predicted disposal</th><th>Confidence</th><th>Time (ms)</th><th>Outcome</th></tr></thead><tbody id="results">{''.join(table_rows)}</tbody></table></div></section>
<script>(()=>{{const rows=[...document.querySelectorAll('#results tr')],mat=document.querySelector('#material'),status=document.querySelector('#status'),q=document.querySelector('#search'),shown=document.querySelector('#shown');function update(){{let n=0;for(const row of rows){{const ok=(mat.value==='all'||row.dataset.material===mat.value)&&(status.value==='all'||row.dataset.status===status.value)&&row.textContent.toLowerCase().includes(q.value.toLowerCase());row.hidden=!ok;if(ok)n++;}}shown.textContent=n+' of '+rows.length+' images shown';}}[mat,status,q].forEach(x=>x.addEventListener('input',update));update();}})();</script>
</body></html>"""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(doc, encoding='utf-8')


def report_from_saved(args) -> None:
    csv_file = args.output / 'results.csv'
    summary_file = args.output / 'summary.json'
    if not csv_file.is_file() or not summary_file.is_file():
        raise ValueError('Report-only requires existing results.csv and summary.json')
    with csv_file.open(newline='', encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) < 450 or min(Counter(r['expected_material'] for r in rows).get(c,0) for c in CLASSES) < 50:
        raise ValueError('Saved results do not include at least 50 images per class and 450 total')
    summary = json.loads(summary_file.read_text(encoding='utf-8'))
    if summary.get('total') != len(rows) or summary.get('classes') != list(CLASSES):
        raise ValueError('Saved summary does not match the nine-class result CSV')
    render_report(rows, summary, args.images, args.output / 'SmartSort_450_Image_Report.html')
    write_per_class_csv(per_class_breakdown(rows), args.output / 'per_class_accuracy.csv')
    print('Rebuilt HTML from saved measurements (no inference):', args.output / 'SmartSort_450_Image_Report.html')


def run_benchmark(args) -> None:
    policy = load_policy(args.rules)
    model_classes = load_checkpoint_classes(args.checkpoint)
    training = load_training_index(args.training_index)
    rows = read_manifest(args.manifest, args.images, training, args.min_per_class,
                         args.min_total, args.near_duplicate_hamming)
    print(f'Validated {len(rows)} HUMAN-REVIEWED images across nine classes; no train/val overlap detected.')
    print('Counts:', dict(Counter(r['expected_material'] for r in rows)))
    if args.validate_only:
        return
    import torch
    from PIL import Image, ImageOps
    from torchvision import models, transforms
    if not args.checkpoint.is_file():
        raise ValueError(f'Missing model checkpoint: {args.checkpoint}')
    device = torch.device(args.device)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if isinstance(state, dict) and 'model_state_dict' in state:
        state = state['model_state_dict']
    load_checkpoint_classes(args.checkpoint, state)
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = torch.nn.Linear(model.last_channel, len(model_classes))
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    preprocess = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(),
        transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    results = []
    for i, row in enumerate(rows, 1):
        start = time.perf_counter()
        material, disposition, confidence, error = 'ERROR', 'ERROR', 0., ''
        try:
            with Image.open(args.images / row['image']) as im:
                x = preprocess(ImageOps.exif_transpose(im).convert('RGB')).unsqueeze(0).to(device)
            with torch.inference_mode():
                probs = torch.softmax(model(x), dim=1)[0]
                confidence_t, index_t = probs.max(dim=0)
                material = model_classes[int(index_t)]
                confidence = float(confidence_t)
                disposition = policy[material]
            if device.type == 'cuda':
                torch.cuda.synchronize()
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        elapsed_ms = (time.perf_counter()-start)*1000
        status, reason = decide(material, row['expected_material'], disposition,
                                row['expected_bin'], confidence, elapsed_ms)
        if error:
            status, reason = 'Failed', 'Inference error: ' + error
        results.append({**row, 'predicted_material':material, 'predicted_bin':disposition,
                        'confidence': confidence, 'elapsed_ms':elapsed_ms,
                        'status':status, 'reason':reason})
        if i % 10 == 0 or i == len(rows):
            print(f'{i}/{len(rows)} images evaluated', flush=True)
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError(f'Output folder is not empty: {args.output}. Choose a fresh output folder.')
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'results.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    summary = summarize(results, policy, str(args.checkpoint), str(device))
    summary['checkpoint_sha256'] = sha256_file(args.checkpoint)
    summary['rules_sha256'] = sha256_file(args.rules)
    summary['manifest_sha256'] = sha256_file(args.manifest)
    summary['training_index_sha256'] = sha256_file(args.training_index)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    render_report(results, summary, args.images, args.output / 'SmartSort_450_Image_Report.html')
    write_per_class_csv(summary['per_class'], args.output / 'per_class_accuracy.csv')
    print('Benchmark complete:', args.output / 'SmartSort_450_Image_Report.html')
    print(f"Material accuracy={summary['material_accuracy']:.2%}; macro-F1={summary['macro_f1']:.3f}; UIowa disposal accuracy={summary['uiowa_disposal_accuracy']:.2%}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--images', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument('--rules', type=Path, default=DEFAULT_RULES)
    p.add_argument('--training-index', type=Path, help='Mandatory train+val SHA256/dHash index created by hash_training.py')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    p.add_argument('--min-per-class', type=int, default=50)
    p.add_argument('--min-total', type=int, default=450)
    p.add_argument('--near-duplicate-hamming', type=int, default=4)
    p.add_argument('--validate-only', action='store_true', help='Check reviewed images and leakage without model inference')
    p.add_argument('--report-only', action='store_true', help='Rebuild HTML from existing results and summary')
    args = p.parse_args(argv)
    if args.min_per_class < 50 or args.min_total < 450:
        p.error('This benchmark requires at least 50 images per class and at least 450 total')
    if args.report_only:
        report_from_saved(args)
    else:
        run_benchmark(args)


if __name__ == '__main__':
    main()
