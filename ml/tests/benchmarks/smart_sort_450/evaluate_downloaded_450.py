"""Run the EXISTING 9-class Smart Sort checkpoint on 450 public test photos.

Inference only. This script never trains, saves weights, modifies images,
changes a manifest, or marks any label as human-reviewed.

The CSV/HTML score is *provisional material-label agreement*, not an
independent certified benchmark or item-verified UIowa disposal accuracy.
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

CLASSES = ('battery', 'cardboard', 'electronics', 'glass', 'light_bulb',
           'paper', 'plastic_bag', 'plastic_container', 'trash')
SUPPORTED = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
# Reporting-policy merge only. The underlying nine-class model and CSV predictions
# are never relabeled, so a genuine eight-output checkpoint is not implied.
POLICY_CLASSES = tuple(label for label in CLASSES if label != 'plastic_bag')
# Seven *reporting* categories. This is not a seven-output model, and batteries
# retain their original identity for safety and disposal routing.
GROUPED_CLASSES = tuple(label for label in CLASSES if label not in ('plastic_bag', 'battery'))
GROUPED_LABELS = {'plastic_bag': 'trash', 'battery': 'electronics'}
ROUTING_DESTINATIONS = ('recycling', 'landfill', 'special_disposal', 'manual_review')

SCRIPT_DIR = Path(__file__).resolve().parent
ML_ROOT = SCRIPT_DIR.parents[2]
DEFAULT_ROOT = ML_ROOT / 'data' / 'benchmarks' / 'smart_sort_450' / 'heldout_450'
DEFAULT_CHECKPOINT = ML_ROOT / 'artifacts' / 'models' / 'mobilenetv2_combined' / 'smart_sort_mobilenetv2_combined.pth'
FIELDS = ('id', 'image', 'expected_material', 'predicted_material', 'correct',
          'confidence', 'elapsed_ms', 'source_dataset', 'source_index', 'sha256',
          'exact_training_overlap', 'near_training_overlap', 'error')


def digest(path: Path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def dhash(path: Path):
    from PIL import Image, ImageOps
    with Image.open(path) as source:
        im = ImageOps.exif_transpose(source).convert('L').resize((9,8))
        px = im.load()
        value = 0
        for y in range(8):
            for x in range(8):
                value = (value << 1) | int(px[x, y] > px[x+1, y])
    return value


def load_manifest(path: Path, root: Path, min_per_class: int=50):
    if not path.is_file():
        raise ValueError(f'Missing manifest: {path}')
    if not root.is_dir():
        raise ValueError(f'Missing images directory: {root}')
    with path.open(newline='', encoding='utf-8-sig') as stream:
        items = list(csv.DictReader(stream))
    ids, paths, counts = set(), set(), Counter()
    for row in items:
        label = row.get('expected_material', '').strip()
        rel = Path(row.get('image', ''))
        if label not in CLASSES or rel.is_absolute() or '..' in rel.parts or len(rel.parts)<2:
            raise ValueError(f'Bad label/image path in manifest: {row}')
        if rel.parts[0] != label:
            raise ValueError(f'Manifest label and image folder disagree: {row["image"]}')
        if rel.suffix.lower() not in SUPPORTED:
            raise ValueError(f'Unsupported image type: {rel}')
        if not (root / rel).is_file():
            raise ValueError(f'Missing downloaded image: {root / rel}')
        if not row.get('id') or row['id'] in ids or rel.as_posix() in paths:
            raise ValueError('Duplicate/missing manifest id or image path')
        ids.add(row['id']); paths.add(rel.as_posix()); counts[label] += 1
    missing = {label:counts[label] for label in CLASSES if counts[label]<min_per_class}
    if len(items)<min_per_class*len(CLASSES) or missing:
        raise ValueError(f'Need at least {min_per_class} per class; found: {dict(counts)}')
    return items


def load_index(path: Path | None):
    if path is None:
        return set(), []
    if not path.is_file():
        raise ValueError(f'Training fingerprint index does not exist: {path}')
    hashes, hashes64 = set(), []
    with path.open(newline='', encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            sha = row.get('sha256', '').strip().lower()
            dh = row.get('dhash', '').strip().lower()
            if len(sha)==64 and all(c in '0123456789abcdef' for c in sha):
                hashes.add(sha)
            if len(dh)==16 and all(c in '0123456789abcdef' for c in dh):
                hashes64.append(int(dh,16))
    if not hashes:
        raise ValueError('Training index had no usable SHA256 hashes')
    return hashes, list(set(hashes64))


def load_model(checkpoint: Path, device: str):
    import torch
    from torchvision import models, transforms
    if not checkpoint.is_file():
        raise ValueError(f'Model checkpoint not found: {checkpoint}')
    sidecar = checkpoint.with_suffix('.classes.json')
    if not sidecar.is_file():
        raise ValueError(f'Checkpoint class metadata not found: {sidecar}')
    parsed = json.loads(sidecar.read_text(encoding='utf-8-sig'))
    labels = parsed.get('classes') if isinstance(parsed, dict) else parsed
    if labels != list(CLASSES):
        raise ValueError(f'Unexpected class order in {sidecar}: {labels!r}')
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if isinstance(weights, dict) and 'model_state_dict' in weights:
        weights = weights['model_state_dict']
    layer = weights.get('classifier.1.weight')
    if layer is None or tuple(layer.shape) != (9,1280):
        raise ValueError('Expected the trained 9-class MobileNetV2 checkpoint')
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = torch.nn.Linear(model.last_channel,9)
    model.load_state_dict(weights, strict=True)
    model.eval().to(device)
    preprocessing = transforms.Compose([
        transforms.Resize((224,224)), transforms.ToTensor(),
        transforms.Normalize([.485,.456,.406],[.229,.224,.225]),
    ])
    return model, preprocessing


def predict(model, preprocessing, image: Path, device: str):
    import torch
    from PIL import Image, ImageOps
    with Image.open(image) as source:
        x = preprocessing(ImageOps.exif_transpose(source).convert('RGB')).unsqueeze(0).to(device)
    with torch.inference_mode():
        probs = torch.softmax(model(x), dim=1)[0]
        confidence, index = probs.max(dim=0)
    return CLASSES[int(index)], float(confidence)


def policy_label(label):
    """Plastic bags and ordinary trash are one *reporting* category."""
    return 'trash' if label == 'plastic_bag' else label



def grouped_policy_label(label):
    """Reporting-only label groups: bag -> trash; battery -> electronics."""
    return GROUPED_LABELS.get(label, label)


def grouped_policy_stats(rows):
    """Secondary seven-category agreement, independently of disposal routing."""
    per = {label: {'images_tested': 0, 'correct': 0, 'incorrect': 0, 'accuracy': 0.0}
           for label in GROUPED_CLASSES}
    confusion = {actual: {predicted: 0 for predicted in GROUPED_CLASSES}
                 for actual in GROUPED_CLASSES}
    newly_correct = {'plastic_bag_to_trash': 0, 'battery_to_electronics': 0}
    for row in rows:
        original_actual = row['expected_material']
        original_pred = row['predicted_material']
        expected = grouped_policy_label(original_actual)
        predicted = grouped_policy_label(original_pred)
        per[expected]['images_tested'] += 1
        if predicted in confusion[expected]:
            confusion[expected][predicted] += 1
        if not row.get('error') and expected == predicted:
            per[expected]['correct'] += 1
            if original_actual != original_pred:
                if original_actual in ('plastic_bag', 'trash') and original_pred in ('plastic_bag', 'trash'):
                    newly_correct['plastic_bag_to_trash'] += 1
                elif original_actual in ('battery', 'electronics') and original_pred in ('battery', 'electronics'):
                    newly_correct['battery_to_electronics'] += 1
    for item in per.values():
        item['incorrect'] = item['images_tested'] - item['correct']
        item['accuracy'] = item['correct'] / item['images_tested'] if item['images_tested'] else 0.0
    total = len(rows)
    correct = sum(item['correct'] for item in per.values())
    return {
        'total': total, 'correct': correct, 'incorrect': total - correct,
        'accuracy': correct / total if total else 0.0,
        'per_class': per, 'confusion_matrix': confusion,
        'newly_correct_by_merge': newly_correct,
        'corrected_by_merge': sum(newly_correct.values()),
        'mapping': GROUPED_LABELS.copy(),
        'description': 'Seven-category reporting ONLY. Network stays nine-output; batteries and electronics may require distinct handling.',
    }


def grouped_acceptance(grouped):
    """Project-specific quality goals; not the CI model publishing policy."""
    per = grouped['per_class']
    defs = {
        'overall_grouped': (grouped['accuracy'], .70, True),
        'paper': (per['paper']['accuracy'], .85, True),
        'cardboard': (per['cardboard']['accuracy'], .85, True),
        'trash_including_bags': (per['trash']['accuracy'], .85, True),
        'glass': (per['glass']['accuracy'], .85, True),
        'plastic_container_target': (per['plastic_container']['accuracy'], .85, False),
        'electronics_including_batteries_target': (per['electronics']['accuracy'], .85, False),
    }
    gates = {name: {'actual': val, 'threshold': goal, 'required': required, 'passed': val >= goal}
             for name, (val, goal, required) in defs.items()}
    return {'gates': gates, 'required_pass': all(g['passed'] for g in gates.values() if g['required']),
            'independent_of_github_publication_gates': True,
            'policy': '70% grouped overall; 85% paper/cardboard/combined trash/glass; plastic containers and combined electronics targets optional'}

def load_disposal_rules(path: Path):
    """Use the same location->material->disposal mapping as the FastAPI app."""
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if data.get('schema_version') != 1 or not isinstance(data.get('locations'), dict):
        raise ValueError(f'Invalid disposal rules schema: {path}')
    location = data.get('default_location')
    entry = data['locations'].get(location)
    if not isinstance(entry, dict) or not isinstance(entry.get('rules'), dict):
        raise ValueError(f'Missing default location routing rules in {path}')
    rules = {}
    for label in CLASSES:
        rule = entry['rules'].get(label)
        disposition = rule.get('disposal') if isinstance(rule, dict) else None
        if disposition not in ROUTING_DESTINATIONS:
            raise ValueError(f'Missing/invalid disposal rule for {label!r} in {path}')
        rules[label] = disposition
    return location, rules


def policy_stats(rows, routing_rules=None, location=None):
    """Re-score raw predictions without changing checkpoint, 450 labels or CSV."""
    merged = {c: {'images_tested': 0, 'correct': 0, 'incorrect': 0, 'accuracy': 0.0}
              for c in POLICY_CLASSES}
    matrix = {a: {p: 0 for p in POLICY_CLASSES} for a in POLICY_CLASSES}
    corrected_by_merge = 0
    for r in rows:
        expected, predicted = r['expected_material'], r['predicted_material']
        actual = policy_label(expected)
        guess = policy_label(predicted)
        merged[actual]['images_tested'] += 1
        if guess == actual and not r.get('error'):
            merged[actual]['correct'] += 1
            if predicted != expected:
                corrected_by_merge += 1
        if guess in matrix[actual]:
            matrix[actual][guess] += 1
    for item in merged.values():
        item['incorrect'] = item['images_tested'] - item['correct']
        item['accuracy'] = item['correct'] / item['images_tested'] if item['images_tested'] else 0.0
    total = len(rows)
    correct = sum(v['correct'] for v in merged.values())
    merged_summary = {
        'total': total, 'correct': correct, 'incorrect': total - correct,
        'accuracy': correct / total if total else 0., 'per_class': merged,
        'confusion_matrix': matrix, 'corrected_by_merge': corrected_by_merge,
        'description': 'Eight-category reporting only; model still has nine outputs',
    }
    threshold_definitions = {
        'overall_merged': (merged_summary['accuracy'], .70, True),
        'paper': (merged['paper']['accuracy'], .85, True),
        'cardboard': (merged['cardboard']['accuracy'], .85, True),
        'trash_merged': (merged['trash']['accuracy'], .85, True),
        'glass': (merged['glass']['accuracy'], .85, True),
        'plastic_container_target': (merged['plastic_container']['accuracy'], .85, False),
    }
    gates = {key: {'actual': actual, 'threshold': limit, 'required': required,
                   'passed': actual >= limit}
             for key, (actual, limit, required) in threshold_definitions.items()}
    acceptance = {
        'gates': gates, 'required_pass': all(g['passed'] for g in gates.values() if g['required']),
        'policy': 'User 70% overall and 85% for paper, cardboard, merged trash and glass; plastic-container target optional',
        'independent_of_github_publication_gates': True,
    }
    routing = None
    if routing_rules is not None:
        by_class = {label: {'images_tested': 0, 'correct': 0, 'incorrect': 0, 'accuracy': 0.}
                    for label in CLASSES}
        confusion = {actual: {pred: 0 for pred in ROUTING_DESTINATIONS}
                     for actual in ROUTING_DESTINATIONS}
        danger = {'special_disposal_sent_to_regular_bin': 0,
                  'recyclable_sent_to_landfill': 0,
                  'landfill_sent_to_recycling': 0,
                  'manual_review_sent_to_regular_bin': 0}
        for r in rows:
            actual = routing_rules[r['expected_material']]
            predicted_label = r['predicted_material']
            predicted = routing_rules.get(predicted_label)
            item = by_class[r['expected_material']]
            item['images_tested'] += 1
            if predicted == actual and not r.get('error'):
                item['correct'] += 1
            if predicted is not None:
                confusion[actual][predicted] += 1
            if actual == 'special_disposal' and predicted in ('recycling', 'landfill'):
                danger['special_disposal_sent_to_regular_bin'] += 1
            if actual == 'recycling' and predicted == 'landfill':
                danger['recyclable_sent_to_landfill'] += 1
            if actual == 'landfill' and predicted == 'recycling':
                danger['landfill_sent_to_recycling'] += 1
            if actual == 'manual_review' and predicted in ('recycling', 'landfill'):
                danger['manual_review_sent_to_regular_bin'] += 1
        for item in by_class.values():
            item['incorrect'] = item['images_tested'] - item['correct']
            item['accuracy'] = item['correct'] / item['images_tested'] if item['images_tested'] else 0.0
        route_correct = sum(v['correct'] for v in by_class.values())
        routing = {
            'location': location, 'total': total, 'correct': route_correct,
            'incorrect': total-route_correct, 'accuracy': route_correct / total if total else 0.,
            'per_class': by_class, 'confusion_matrix': confusion,
            'safety_counts': danger,
            'ground_truth_limitation': 'Disposal destination inferred from UNREVIEWED public material labels. Cannot verify cleanliness, battery chemistry, bulb type, or item-level eligibility.',
            'plastic_bag_expected_disposal': routing_rules['plastic_bag'],
            'trash_expected_disposal': routing_rules['trash'],
        }
    return merged_summary, acceptance, routing


def stats(rows, routing_rules=None, location=None):
    total=len(rows)
    per={}
    matrix={a:{p:0 for p in CLASSES} for a in CLASSES}
    correct_total=0
    for cls in CLASSES:
        these=[r for r in rows if r['expected_material']==cls]
        correct=sum(str(r['correct']).strip().lower() in ('true','1','yes') for r in these)
        count=len(these)
        correct_total+=correct
        per[cls]={
            'images_tested':count, 'correct':correct, 'incorrect':count-correct,
            'accuracy':correct/count if count else 0.,
            'incorrect_fraction':(count-correct)/count if count else 0.,
            'exact_overlap':sum(str(r.get('exact_training_overlap','')).lower()=='true' for r in these),
            'near_overlap':sum(str(r.get('near_training_overlap','')).lower()=='true' for r in these),
        }
    for r in rows:
        actual=r['expected_material']; pred=r['predicted_material']
        if actual in matrix and pred in matrix[actual]:
            matrix[actual][pred]+=1
    merged_summary, acceptance, routing = policy_stats(rows, routing_rules, location)
    grouped_summary = grouped_policy_stats(rows)
    grouped_gates = grouped_acceptance(grouped_summary)
    return {'total':total, 'correct':correct_total, 'incorrect':total-correct_total,
            'accuracy':correct_total/total if total else 0.,
            'per_class':per, 'confusion_matrix':matrix,
            'exact_overlap_count':sum(x['exact_overlap'] for x in per.values()),
            'near_overlap_count':sum(x['near_overlap'] for x in per.values()),
            'inference_errors':sum(bool(r.get('error')) for r in rows),
            'average_inference_ms':statistics.mean(float(r['elapsed_ms']) for r in rows) if rows else 0.,
            'measured_at_utc':datetime.now(timezone.utc).isoformat(),
            'ground_truth':'Provisional public-dataset material labels (NOT human-reviewed)',
            'disposal_routing_evaluated':routing is not None,
            'merged_material':merged_summary,
            'grouped_material':grouped_summary,
            'acceptance':acceptance,
            'acceptance_grouped':grouped_gates,
            'routing':routing,
            'training_performed':False}


def policy_html(summary):
    'Secondary, clearly labeled policy metrics; raw material accuracy remains.'
    esc = lambda value: html.escape(str(value), quote=True)
    merged = summary['merged_material']
    cells = []
    for label in POLICY_CLASSES:
        result = merged['per_class'][label]
        cells.append(f'<tr><td>{esc(label)}</td><td>{result["images_tested"]}</td>'
                     f'<td>{result["correct"]}</td><td>{result["incorrect"]}</td>'
                     f'<td>{result["accuracy"]:.1%}</td></tr>')
    gates = []
    for label, value in summary['acceptance']['gates'].items():
        gates.append(f'<tr><td>{esc(label)}</td><td>{value["actual"]:.1%}</td>'
                     f'<td>{value["threshold"]:.0%}</td>'
                     f'<td>{"PASS" if value["passed"] else "FAIL"}'
                     f'{" (optional)" if not value["required"] else ""}</td></tr>')
    seven = summary['grouped_material']
    seven_rows = []
    for label in GROUPED_CLASSES:
        val = seven['per_class'][label]
        seven_rows.append(f'<tr><td>{esc(label)}</td><td>{val["images_tested"]}</td>'
                          f'<td>{val["correct"]}</td><td>{val["incorrect"]}</td>'
                          f'<td>{val["accuracy"]:.1%}</td></tr>')
    grouped_gate_rows = []
    for name, gate in summary['acceptance_grouped']['gates'].items():
        grouped_gate_rows.append(f'<tr><td>{esc(name)}</td><td>{gate["actual"]:.1%}</td>'
                                 f'<td>{gate["threshold"]:.0%}</td><td>{"PASS" if gate["passed"] else "FAIL"}'
                                 f'{" (optional)" if not gate["required"] else ""}</td></tr>')
    grouped_html = f'''<section><h2>Both proposed merges (7 reporting categories)</h2>
<p><strong>Plastic bag → trash; battery → electronics.</strong> These are <em>reporting-only</em> groups, NOT a new seven-output checkpoint, and do not authorize batteries for ordinary electronics bins or regular trash.</p>
<div class="stats"><div class="tile">Grouped accuracy<strong>{seven['accuracy']:.2%}</strong></div>
<div class="tile">Grouped correct<strong>{seven['correct']}/{seven['total']}</strong></div>
<div class="tile">Bag→trash extra matches<strong>{seven['newly_correct_by_merge']['plastic_bag_to_trash']}</strong></div>
<div class="tile">Battery→electronics extra matches<strong>{seven['newly_correct_by_merge']['battery_to_electronics']}</strong></div></div>
<div class="scroll"><table><thead><tr><th>Reporting category</th><th>Test images</th><th>Correct</th><th>Incorrect</th><th>Accuracy</th></tr></thead><tbody>{''.join(seven_rows)}</tbody></table></div>
<h3>Combined-merge acceptance checks</h3>
<div class="scroll"><table><thead><tr><th>Metric</th><th>Actual</th><th>Target</th><th>Status</th></tr></thead><tbody>{''.join(grouped_gate_rows)}</tbody></table></div></section>'''
    block = f'''<section><h2>Policy-adjusted material scoring (8 reporting categories)</h2>
<p><strong>Plastic bags are treated as trash for scoring only.</strong> No network output classes or training weights have changed.</p>
<div class="stats"><div class="tile">Merged-category accuracy<strong>{merged['accuracy']:.2%}</strong></div>
<div class="tile">Correct<strong>{merged['correct']} / {merged['total']}</strong></div>
<div class="tile">Newly counted by merge<strong>{merged['corrected_by_merge']}</strong></div></div>
<div class="scroll"><table><thead><tr><th>Reporting category</th><th>Images</th><th>Correct</th><th>Incorrect</th><th>Accuracy</th></tr></thead><tbody>{''.join(cells)}</tbody></table></div>
<h3>Project acceptance checks (not GitHub publication gates)</h3>
<div class="scroll"><table><thead><tr><th>Metric</th><th>Actual</th><th>Target</th><th>Status</th></tr></thead><tbody>{''.join(gates)}</tbody></table></div></section>'''
    route = summary.get('routing')
    if route:
        by = []
        for label in CLASSES:
            result = route['per_class'][label]
            by.append(f'<tr><td>{esc(label)}</td><td>{result["correct"]}/{result["images_tested"]}</td>'
                      f'<td>{result["accuracy"]:.1%}</td></tr>')
        safety = ''.join(f'<li>{esc(k.replace("_", " "))}: <strong>{v}</strong></li>'
                         for k, v in route['safety_counts'].items())
        block += f'''<section><h2>Disposal-routing agreement (provisional)</h2>
<p><strong>{route['accuracy']:.2%} ({route['correct']}/{route['total']})</strong> for {esc(route['location'])}; routing decisions inferred from source material labels and the supplied location-specific rules.</p>
<p>{esc(route['ground_truth_limitation'])}</p>
<div class="scroll"><table><thead><tr><th>Original source class</th><th>Correctly routed</th><th>Agreement</th></tr></thead><tbody>{''.join(by)}</tbody></table></div>
<h3>Disposal safety / misrouting warnings</h3><ul>{safety}</ul></section>'''
    else:
        block += '<section><h2>Disposal routing not evaluated</h2><p>Provide --rules path/to/uiowa.json to compute routing agreement.</p></section>'
    return grouped_html + block


def make_html(rows, summary: dict, root: Path, path: Path):
    esc=lambda t:html.escape(str(t), quote=True)
    cards=[]; trs=[]; lines=[]
    for label in CLASSES:
        p=summary['per_class'][label]
        ratio=100*p['accuracy']; wrong=100*p['incorrect_fraction']
        cards.append(f'''<article class="classcard"><h3>{esc(label.replace('_',' ').title())}</h3>
            <div class="big">{ratio:.1f}% accuracy</div>
            <div class="bar"><div class="yes" style="width:{ratio:.4f}%"></div><div class="no" style="width:{wrong:.4f}%"></div></div>
            <div class="stat">✓ {p['correct']} / {p['images_tested']} correct ({ratio:.1f}%)</div>
            <div class="stat">✗ {p['incorrect']} / {p['images_tested']} incorrect ({wrong:.1f}%)</div></article>''')
        trs.append(f'<tr><td>{esc(label)}</td><td>{p["images_tested"]}</td><td>{p["correct"]}</td><td>{p["incorrect"]}</td><td>{ratio:.1f}%</td><td>{wrong:.1f}%</td></tr>')
    head = ''.join(f'<th>{esc(c)}</th>' for c in CLASSES)
    confusion=[]
    for actual in CLASSES:
        cells=''.join(f'<td class="{ "diag" if actual==p else "" }">{summary["confusion_matrix"][actual][p]}</td>' for p in CLASSES)
        confusion.append(f'<tr><th>{esc(actual)}</th>{cells}</tr>')
    for r in rows:
        rel=r['image'].replace('\\','/')
        # Link to source file; no embedded data, no duplicated photographs.
        thumb = path.parent / 'thumbnails' / f"{r['id']}.jpg"
        file_uri = f"thumbnails/{r['id']}.jpg" if thumb.is_file() else (root/rel).resolve().as_uri()
        good=str(r['correct']).lower()=='true'
        lines.append(f'''<tr data-class="{esc(r['expected_material'])}" data-result="{'correct' if good else 'incorrect'}">
          <td>{esc(r['id'])}</td><td><a href="{esc(file_uri)}"><img loading="lazy" src="{esc(file_uri)}" alt="test image"></a><small>{esc(rel)}</small></td>
          <td>{esc(r['expected_material'])}</td><td>{esc(r['predicted_material'])}</td><td>{'Correct' if good else 'Incorrect'}</td>
          <td>{float(r['confidence'])*100:.1f}%</td><td>{float(r['elapsed_ms']):.1f}</td>
          <td>{'YES' if str(r.get('exact_training_overlap','')).lower()=='true' else ''}</td></tr>''')
    opts=''.join(f'<option value="{esc(c)}">{esc(c)}</option>' for c in CLASSES)
    caution='''These are <strong>provisional source-label agreement</strong> numbers: public labels are NOT human-reviewed; disposal results, if shown, are rule-based proxies, not item-level verified decisions. No model weights were changed by this test.'''
    additional = policy_html(summary)
    doc=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Smart Sort — 450 public-photo material evaluation</title>
<style>body{{font:15px system-ui,Segoe UI,sans-serif;color:#182437;background:#f4f7fb;max-width:1500px;margin:22px auto;padding:0 18px}}
h1{{margin-bottom:6px}}.sub{{color:#576477}}.notice{{background:#fff9e9;border-left:4px solid #d89c19;padding:15px;border-radius:6px;line-height:1.55}}
.stats{{display:flex;flex-wrap:wrap;gap:12px;margin:18px 0}}.tile,.classcard,section{{background:white;padding:16px;border-radius:12px;box-shadow:0 2px 10px #1724370b}}
.tile{{min-width:150px}}.tile strong{{display:block;font-size:26px;margin-top:5px}}.classgrid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(245px,1fr));gap:13px;margin:18px 0}}
.classcard h3{{margin:0 0 8px}}.big{{font-size:24px;font-weight:750}}.bar{{display:flex;height:14px;border-radius:8px;overflow:hidden;background:#dedfe3;margin:13px 0}}
.yes{{background:#16833a}}.no{{background:#cf3535}}.stat{{margin:5px 0}}section{{margin:18px 0}}.scroll{{overflow-x:auto;max-height:800px}}
table{{width:100%;border-collapse:collapse;font-size:13px}}th,td{{padding:8px;border-bottom:1px solid #e0e5ec;text-align:left;white-space:nowrap}}th{{background:#e8eef7;position:sticky;top:0}}.diag{{background:#dff4e5;font-weight:700}}
img{{width:92px;height:76px;object-fit:contain}}td small{{display:block;max-width:240px;overflow-wrap:anywhere;white-space:normal;color:#657187}}
select,input{{padding:8px;margin:4px}}tr[hidden]{{display:none}}</style></head><body>
<h1>Smart Sort — public image material test</h1><p class="sub">Pretrained nine-class MobileNetV2 · {summary['total']} labeled public photographs · No training performed</p>
<p class="notice">{caution}</p>
<div class="stats"><div class="tile">Overall correct<strong>{summary['correct']} / {summary['total']}</strong></div>
<div class="tile">Overall material accuracy<strong>{summary['accuracy']:.1%}</strong></div><div class="tile">Incorrect<strong>{summary['incorrect']}</strong></div>
<div class="tile">Exact training overlaps flagged<strong>{summary['exact_overlap_count']}</strong></div>
<div class="tile">Potential near overlaps flagged<strong>{summary['near_overlap_count']}</strong></div></div>
{additional}
<section><h2>Each class: correct vs incorrect</h2><p>Accuracy = correct model predictions divided by total public-labeled images for that class.</p>
<div class="classgrid">{''.join(cards)}</div><div class="scroll"><table><thead><tr><th>Class</th><th>Images</th><th>Correct</th><th>Incorrect</th><th>Correct %</th><th>Incorrect %</th></tr></thead><tbody>{''.join(trs)}</tbody></table></div></section>
<section><h2>Material confusion matrix</h2><div class="scroll"><table><thead><tr><th>Actual / Predicted</th>{head}</tr></thead><tbody>{''.join(confusion)}</tbody></table></div></section>
<section><h2>All image predictions</h2><label>Class <select id="cls"><option value="all">All</option>{opts}</select></label>
<label>Outcome <select id="outcome"><option value="all">All</option><option value="correct">Correct</option><option value="incorrect">Incorrect</option></select></label>
<label>Filter <input id="q" placeholder="Search file names and labels"></label><span id="shown"></span>
<div class="scroll"><table><thead><tr><th>ID</th><th>Image</th><th>Expected (source)</th><th>Predicted</th><th>Result</th><th>Confidence</th><th>Latency ms</th><th>Training exact overlap</th></tr></thead>
<tbody id="rows">{''.join(lines)}</tbody></table></div></section>
<p class="sub">Photos retain their original source provenance in the accompanying results.csv. Near-duplicate matches may be false positives, while missed overlap remains possible because the Kaggle dataset inventory may be more complete than the indexed local folders.</p>
<script>(()=>{{const rows=[...document.querySelectorAll('#rows tr')],c=document.querySelector('#cls'),o=document.querySelector('#outcome'),q=document.querySelector('#q'),s=document.querySelector('#shown');
function refresh(){{let n=0;for(const r of rows){{const show=(c.value==='all'||r.dataset.class===c.value)&&(o.value==='all'||r.dataset.result===o.value)&&r.textContent.toLowerCase().includes(q.value.toLowerCase());r.hidden=!show;if(show)n++}}s.textContent=' '+n+' of '+rows.length+' shown'}}[c,o,q].forEach(e=>e.addEventListener('input',refresh));refresh()}})()</script></body></html>'''
    path.write_text(doc,encoding='utf-8')


def write_summaries(rows, summary, images:Path, output:Path):
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    with (output/'per_class_accuracy.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=['class','images_tested','correct','incorrect','accuracy_percent','incorrect_percent','exact_training_overlap','near_training_overlap'])
        writer.writeheader()
        for cls in CLASSES:
            p=summary['per_class'][cls]
            writer.writerow({'class':cls,'images_tested':p['images_tested'],'correct':p['correct'],'incorrect':p['incorrect'],
                             'accuracy_percent':round(100*p['accuracy'],2),'incorrect_percent':round(100*p['incorrect_fraction'],2),
                             'exact_training_overlap':p['exact_overlap'],'near_training_overlap':p['near_overlap']})
    with (output/'confusion_matrix.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.writer(stream);writer.writerow(['actual\\predicted',*CLASSES])
        for cls in CLASSES:
            writer.writerow([cls,*[summary['confusion_matrix'][cls][p] for p in CLASSES]])
    merged = summary['merged_material']
    with (output/'merged_per_class_accuracy.csv').open('w',newline='',encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['class','images_tested','correct','incorrect','accuracy_percent'])
        for label in POLICY_CLASSES:
            v = merged['per_class'][label]
            writer.writerow([label,v['images_tested'],v['correct'],v['incorrect'],round(v['accuracy']*100,2)])
    with (output/'merged_confusion_matrix.csv').open('w',newline='',encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['actual\\predicted',*POLICY_CLASSES])
        for label in POLICY_CLASSES:
            writer.writerow([label,*[merged['confusion_matrix'][label][p] for p in POLICY_CLASSES]])
    grouped = summary['grouped_material']
    with (output/'grouped_per_class_accuracy.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['class','images_tested','correct','incorrect','accuracy_percent'])
        for label in GROUPED_CLASSES:
            item = grouped['per_class'][label]
            writer.writerow([label,item['images_tested'],item['correct'],item['incorrect'],round(item['accuracy']*100,2)])
    with (output/'grouped_confusion_matrix.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['actual\\predicted', *GROUPED_CLASSES])
        for label in GROUPED_CLASSES:
            writer.writerow([label, *[grouped['confusion_matrix'][label][p] for p in GROUPED_CLASSES]])
    with (output/'grouped_acceptance.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['metric','actual_percent','target_percent','required','passed'])
        for key, item in summary['acceptance_grouped']['gates'].items():
            writer.writerow([key,round(item['actual']*100,2),round(item['threshold']*100,2),
                             item['required'],item['passed']])
    if summary.get('routing') is not None:
        with (output/'routing_per_class_accuracy.csv').open('w',newline='',encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['class','images_tested','correct','incorrect','accuracy_percent'])
            for label in CLASSES:
                v = summary['routing']['per_class'][label]
                writer.writerow([label,v['images_tested'],v['correct'],v['incorrect'],round(v['accuracy']*100,2)])
        with (output/'routing_confusion_matrix.csv').open('w',newline='',encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['actual\\predicted',*ROUTING_DESTINATIONS])
            for destination in ROUTING_DESTINATIONS:
                writer.writerow([destination,*[summary['routing']['confusion_matrix'][destination][p] for p in ROUTING_DESTINATIONS]])
    make_html(rows,summary,images,output/'SmartSort_450_Material_Only_Report.html')


def run(args):
    root=args.root.resolve(); images=root/'images'; manifest=root/'manifest.csv'
    output=args.output.resolve() if args.output else ML_ROOT/'reports'/'benchmarks'/'smart_sort_450'/'material_only'
    rows=load_manifest(manifest,images,min_per_class=50)
    checkpoint=args.checkpoint.resolve()
    chk=digest(checkpoint)
    manifest_hash=digest(manifest)
    index_hash=digest(args.training_index) if args.training_index else None
    existing_hashes, existing_dhashes=load_index(args.training_index)
    output.mkdir(parents=True,exist_ok=True)
    info_path=output/'run_info.json'; results_file=output/'results.csv'
    run_info={'checkpoint':str(checkpoint),'checkpoint_sha256':chk,'manifest_sha256':manifest_hash,
              'training_index_sha256':index_hash,'source_labels':'provisional','training_performed':False}
    if info_path.exists():
        old=json.loads(info_path.read_text(encoding='utf-8'))
        if old!=run_info:
            raise ValueError(f'Inputs changed since the previous run. Use a different --output, not the old result folder: {output}')
    elif results_file.exists():
        raise ValueError('results.csv exists without run_info.json; choose a new --output folder')
    else:
        info_path.write_text(json.dumps(run_info,indent=2),encoding='utf-8')
    previous=[]
    if results_file.exists():
        with results_file.open(newline='',encoding='utf-8-sig') as file:
            previous=list(csv.DictReader(file))
    if len(previous)>len(rows) or any(previous[i]['id']!=rows[i]['id'] or previous[i]['image']!=rows[i]['image'] for i in range(len(previous))):
        raise ValueError('Saved results do not match the selected manifest order; choose new --output')
    if len(previous)<len(rows):
        import torch
        torch.set_num_threads(max(1,args.threads))
        model, preprocessing=load_model(checkpoint,args.device)
        with results_file.open('a',newline='',encoding='utf-8') as file:
            writer=csv.DictWriter(file,fieldnames=FIELDS)
            if not previous:
                writer.writeheader();file.flush()
            for i,row in enumerate(rows[len(previous):],len(previous)+1):
                path=images/row['image']
                started=time.perf_counter()
                found='ERROR';conf=0.;error=''
                try:
                    found,conf=predict(model,preprocessing,path,args.device)
                except Exception as exc:
                    error=f'{type(exc).__name__}: {exc}'
                elapsed=(time.perf_counter()-started)*1000
                sha=digest(path)
                known_sha=row.get('sha256','').strip().lower()
                if known_sha and known_sha!=sha:
                    raise ValueError(f'Image has changed since manifest creation: {path}')
                exact=sha in existing_hashes
                # dHash distance <=4 is a warning only, not proof.
                near=bool(existing_dhashes) and min((dhash(path)^old).bit_count() for old in existing_dhashes)<=4
                rec={'id':row['id'],'image':row['image'],'expected_material':row['expected_material'],
                     'predicted_material':found,'correct':found==row['expected_material'],
                     'confidence':round(conf,6),'elapsed_ms':round(elapsed,2),
                     'source_dataset':row.get('source_dataset',''), 'source_index':row.get('source_index',''),
                     'sha256':sha,'exact_training_overlap':exact,'near_training_overlap':near,'error':error}
                writer.writerow(rec);file.flush()
                previous.append({k:str(v) for k,v in rec.items()})
                if i%10==0 or i==len(rows):
                    print(f'Evaluated {i}/{len(rows)} images',flush=True)
    rules_path = getattr(args, 'rules', None)
    location, routing_rules = load_disposal_rules(rules_path) if rules_path else (None, None)
    summary=stats(previous, routing_rules=routing_rules, location=location)
    summary['routing_rules_sha256'] = digest(Path(rules_path)) if rules_path else None
    summary.update({'checkpoint_sha256':chk,'manifest_sha256':manifest_hash,'training_index_sha256':index_hash})
    write_summaries(previous,summary,images,output)
    print(f'FINISHED: {summary["correct"]}/{summary["total"]} labels matched; provisional accuracy {summary["accuracy"]:.2%}')
    print(f'MERGED bag+trash: {summary["merged_material"]["correct"]}/{summary["total"]} ({summary["merged_material"]["accuracy"]:.2%})')
    print(f'GROUPED bag+trash, battery+electronics: {summary["grouped_material"]["correct"]}/{summary["total"]} ({summary["grouped_material"]["accuracy"]:.2%})')
    if summary['routing']:
        print(f'UIOWA disposal agreement (provisional): {summary["routing"]["correct"]}/{summary["total"]} ({summary["routing"]["accuracy"]:.2%})')
    print('Report:',output/'SmartSort_450_Material_Only_Report.html')
    print('No training. No model or source images modified.')



def rescore_results(source_csv: Path, output: Path, rules_path: Path | None):
    """Regenerate reports from trusted inference CSV; run NO inference/training."""
    import shutil
    source_csv = source_csv.resolve()
    output = output.resolve()
    if not source_csv.is_file():
        raise ValueError(f'Missing prior predictions: {source_csv}')
    if output.exists():
        raise ValueError(f'Rescore output folder already exists, refusing to overwrite: {output}')
    with source_csv.open(newline='', encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    counts = Counter()
    ids = set()
    for row in rows:
        actual, guess = row.get('expected_material'), row.get('predicted_material')
        if actual not in CLASSES or guess not in (*CLASSES, 'ERROR'):
            raise ValueError(f'Bad source material label or prediction in result: {actual!r}, {guess!r}')
        ident = row.get('id')
        if not ident or ident in ids:
            raise ValueError(f'Duplicate/missing image ID: {ident!r}')
        ids.add(ident)
        counts[actual] += 1
        correct = str(row.get('correct', '')).strip().lower() in ('true','1','yes')
        if correct != (actual == guess and not row.get('error')):
            raise ValueError(f'Inconsistent original correctness field on {ident}')
    if len(rows) < 450 or any(counts[label] < 50 for label in CLASSES):
        raise ValueError(f'Rescore requires complete nine-class 450-image CSV: {dict(counts)}')
    location, routing_rules = load_disposal_rules(rules_path) if rules_path else (None, None)
    summary = stats(rows, routing_rules, location)
    summary['routing_rules_sha256'] = digest(rules_path) if rules_path else None
    summary['rescore_only'] = True
    summary['source_results_sha256'] = digest(source_csv)
    output.mkdir(parents=True)
    shutil.copy2(source_csv, output / 'results.csv')
    old_thumbs = source_csv.parent / 'thumbnails'
    if old_thumbs.is_dir():
        shutil.copytree(old_thumbs, output / 'thumbnails')
    write_summaries(rows, summary, source_csv.parent / 'images', output)
    provenance = {'rescore_only': True, 'training_performed': False,
                  'inference_performed': False, 'source_results_csv': str(source_csv),
                  'source_results_sha256': digest(source_csv),
                  'routing_rules_sha256': digest(rules_path) if rules_path else None}
    (output / 'rescore_provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    print(f'RESCORED old CSV (NO inference): 9-class={summary["correct"]}/{summary["total"]}, '
          f'bag+trash={summary["merged_material"]["correct"]}/{summary["total"]}, '
          f'both merges={summary["grouped_material"]["correct"]}/{summary["total"]}')
    print('Report:', output / 'SmartSort_450_Material_Only_Report.html')

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=DEFAULT_ROOT,help='Contains manifest.csv and images/')
    parser.add_argument('--checkpoint',type=Path,default=DEFAULT_CHECKPOINT)
    parser.add_argument('--output',type=Path,help='Results folder; defaults to ml/reports/benchmarks/smart_sort_450/material_only')
    parser.add_argument('--training-index',type=Path,help='Optional existing SHA256/dHash inventory, just flag overlap; no training')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--rules',type=Path,
                        help='Optional ml/config/rules/uiowa.json; calculates separate provisional disposal-routing agreement')
    parser.add_argument('--rescore-results', type=Path,
                        help='Existing benchmark results.csv; score existing predictions without loading checkpoint or images')
    args=parser.parse_args(argv)
    if args.rescore_results:
        if not args.output:
            parser.error('--rescore-results requires a new --output folder')
        rescore_results(args.rescore_results, args.output, args.rules)
    else:
        run(args)

if __name__=='__main__':
    main()
