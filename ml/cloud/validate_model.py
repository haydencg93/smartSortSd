#!/usr/bin/env python3
"""Verify the existing Kaggle Smart Sort model without automatically deploying it.

Only structural/provenance failures exit nonzero. A valid candidate below any
quality gate exits zero with approved=false. These training-set validation gates
are NOT a substitute for a truly independent, reviewed camera-image benchmark.
"""
import argparse
import ast
import csv
import hashlib
import json
import math
import os
import re
from pathlib import Path

BASENAME = 'smart_sort_classifier'
VALID_DISPOSALS = {'recycling', 'landfill', 'special_disposal', 'manual_review'}


def append_github_file(env_name, lines):
    path = os.environ.get(env_name)
    if path:
        with open(path, 'a', encoding='utf-8') as stream:
            stream.write('\n'.join(lines) + '\n')


def sha256_file(path):
    # Stream large checkpoints rather than loading them twice into RAM.
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def supported_classes(setup_script):
    """Read the only source-of-truth taxonomy without running dataset preparation."""
    tree = ast.parse(setup_script.read_text(encoding='utf-8'), filename=str(setup_script))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'CLASSES'
                                                 for t in node.targets):
            labels = ast.literal_eval(node.value)
            if (not isinstance(labels, (tuple, list)) or len(labels) < 2
                    or any(not isinstance(s, str) or not s for s in labels)
                    or len(set(labels)) != len(labels)):
                break
            return set(labels)
    raise SystemExit(f'Could not obtain valid CLASSES from {setup_script}')


def sha256_text_file(path):
    """Hash UTF-8 source text in the same newline-normalized form embedded in Kaggle."""
    return hashlib.sha256(path.read_text(encoding='utf-8-sig').encode('utf-8')).hexdigest()


def number(value, description):
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise SystemExit(f'Missing or malformed {description}: {value!r}') from exc
    if not math.isfinite(result) or not 0 <= result <= 1:
        raise SystemExit(f'{description} must be finite and between 0 and 1: {result}')
    return result


def validate(args):
    import torch

    directory = Path(args.directory)
    paths = {
        'model': directory / f'{BASENAME}.pth',
        'classes': directory / f'{BASENAME}.classes.json',
        'metrics': directory / f'{BASENAME}.metrics.json',
        'provenance': directory / 'cloud_run.json',
        'test_predictions': directory / 'test_predictions.csv',
        'source_manifest': directory / 'source_manifest.json',
        'epoch_metrics': directory / 'epoch_metrics.csv',
        'epoch_image_metrics': directory / 'epoch_image_metrics.csv',
        'class_epoch_metrics': directory / 'class_epoch_metrics.csv',
        'candidate_comparison': directory / 'candidate_comparison.csv',
        'architecture_selection': directory / 'architecture_selection.json',
        'report': directory / 'SmartSort_Training_Report.html',
        'workbook': directory / 'SmartSort_Training_Metrics.xlsx',
    }
    for name, path in paths.items():
        if not path.is_file():
            raise SystemExit(f'Missing required Kaggle output {name}: {path}')

    root = Path(__file__).resolve().parents[1]
    source_root = root / 'src' / 'smartsort_ml'
    import sys
    sys.path.insert(0, str(root / 'src'))
    train_script, setup_script = source_root / 'train_data.py', source_root / 'setup_data.py'
    model_utils_script, split_script = source_root / 'model_utils.py', source_root / 'split_policy.py'
    benchmark_script = source_root / 'benchmark_architectures.py'
    evaluator_script = source_root / 'evaluate_test.py'
    report_script = source_root / 'generate_training_report.py'
    workbook_script = source_root / 'export_metrics_workbook.py'
    app_script = source_root / 'app.py'
    rules_path = root / 'config' / 'rules' / 'uiowa.json'
    test_metrics_path = directory / 'test_metrics.json'
    for path in (train_script, setup_script, model_utils_script, split_script,
                 benchmark_script, evaluator_script, report_script, workbook_script,
                 app_script, rules_path, test_metrics_path):
        if not path.is_file():
            raise SystemExit(f'Missing current Smart Sort source, test results, or rules: {path}')

    class_meta = json.loads(paths['classes'].read_text(encoding='utf-8'))
    labels = class_meta.get('classes') if isinstance(class_meta, dict) else class_meta
    architecture = class_meta.get('architecture', 'mobilenet_v2') if isinstance(class_meta, dict) else 'mobilenet_v2'
    metrics = json.loads(paths['metrics'].read_text(encoding='utf-8'))
    test_metrics = json.loads(test_metrics_path.read_text(encoding='utf-8'))
    run = json.loads(paths['provenance'].read_text(encoding='utf-8'))
    if (not isinstance(labels, list) or len(labels) < 2
            or not all(isinstance(s, str) and s for s in labels)
            or labels != sorted(set(labels))
            or metrics.get('classes') != labels):
        raise SystemExit('Invalid/unordered class metadata or metrics class mismatch')
    unknown = sorted(set(labels) - supported_classes(setup_script))
    if unknown:
        raise SystemExit(f'Outdated or unrecognized model class labels: {unknown}. '
                         'Rebuild the prepared dataset using the current setup_data.py.')
    rules = json.loads(rules_path.read_text(encoding='utf-8'))
    uiowa = rules.get('locations', {}).get('uiowa', {}).get('rules', {})
    missing = sorted(set(labels) - set(uiowa))
    if missing or any(uiowa[label].get('disposal') not in VALID_DISPOSALS for label in labels):
        raise SystemExit(f'No valid UIowa disposal routing for model labels: {missing}')

    digest = sha256_file(paths['model'])
    if run.get('model_sha256') != digest:
        raise SystemExit('Model SHA256 disagrees with Kaggle provenance file')
    if run.get('selected_architecture') != architecture:
        raise SystemExit('Selected architecture in provenance disagrees with checkpoint metadata')
    runner_script = Path(__file__).with_name('kaggle_runner.py')
    if run.get('runner_source_sha256') != sha256_text_file(runner_script):
        raise SystemExit('Kaggle runner source hash differs from the current repository; launch training again')
    source_commit = str(run.get('source_commit', ''))
    if not re.fullmatch(r'[0-9a-f]{40}', source_commit) or source_commit == '0' * 40:
        raise SystemExit('Run source_commit is invalid (requires an actual GitHub commit SHA)')
    source_files = {
        'train_data.py': train_script,
        'setup_data.py': setup_script,
        'model_utils.py': model_utils_script,
        'split_policy.py': split_script,
        'benchmark_architectures.py': benchmark_script,
        'evaluate_test.py': evaluator_script,
        'generate_training_report.py': report_script,
        'export_metrics_workbook.py': workbook_script,
        'app.py': app_script,
    }
    recorded_hashes = run.get('source_hashes')
    if not isinstance(recorded_hashes, dict):
        raise SystemExit('Kaggle provenance is missing embedded source hashes')
    for name, script in source_files.items():
        if recorded_hashes.get(name) != sha256_text_file(script):
            raise SystemExit(f'Kaggle source hash for {name} differs from the current GitHub code. '
                             'This is a stale model candidate; launch training again.')

    if (int(metrics.get('min_epochs', 0)) < 25
            or int(metrics.get('max_epochs', 51)) > 50
            or int(metrics.get('completed_epochs', 0)) < 25
            or int(metrics.get('completed_epochs', 0)) > 50):
        raise SystemExit('Selected candidate must complete between 25 and 50 epochs under the approved schedule')
    history = metrics.get('history')
    if not isinstance(history, list) or not history:
        raise SystemExit('No validation history in metrics.json')
    epoch = metrics.get('best_epoch')
    try:
        if not isinstance(epoch, int) or epoch < 1:
            raise ValueError('Invalid best_epoch')
        best = metrics.get('best_validation')
        if not isinstance(best, dict):
            raise ValueError('Missing selected checkpoint validation summary')
        f1 = number(best['f1_macro'], 'best validation macro-F1')
        acc = number(best['accuracy'], 'best validation accuracy')
        last_best = float(metrics['best_val_macro_f1'])
        if not math.isfinite(last_best) or abs(last_best - f1) > 2e-5:
            raise ValueError('best_val_macro_f1 disagrees with selected validation summary')
        if abs(float(metrics['best_val_accuracy']) - acc) > 2e-5:
            raise ValueError('best_val_accuracy disagrees with selected validation summary')
        per_class = best.get('per_class')
        if not isinstance(per_class, dict) or not per_class:
            raise ValueError('Missing reporting-category precision/recall/F1 values')
        recalls = {label: number(values['recall'], f'{label} recall')
                   for label, values in per_class.items()}
        if 'Glass' not in recalls or 'Trash' not in recalls:
            raise ValueError('Validation summary must include Glass and Trash categories')
        if any(int(values.get('support', 0)) < 5 for values in per_class.values()):
            raise ValueError('At least five validation images are required in each reported category')
        low_confidence = number(best['below_50pct_confidence_rate'],
                                'fraction of validation images with confidence below 50%')
        history_f1 = [number(item['validation']['f1_macro'], 'historical validation macro-F1')
                      for item in history]
        if any(value > f1 + 2e-5 for value in history_f1):
            raise ValueError('best_epoch is inconsistent with validation history')
        best_history_item = next(item for item in history if item['epoch'] == epoch)
        if abs(float(best_history_item['validation']['f1_macro']) - f1) > 2e-5:
            raise ValueError('best_epoch and best_validation summary disagree')
    except (KeyError, TypeError, ValueError, StopIteration) as exc:
        raise SystemExit(f'Malformed or inconsistent validation metrics: {exc}') from exc

    # Per-class epoch history is aggregated to the partner-facing categories only.
    allowed_epoch_categories = {'Cardboard', 'Electronics', 'Glass', 'Paper', 'Trash',
                                'Plastic Container', 'Aluminum Can', 'Other materials'}
    with paths['class_epoch_metrics'].open(newline='', encoding='utf-8-sig') as stream:
        class_epoch_rows = list(csv.DictReader(stream))
    if not class_epoch_rows:
        raise SystemExit('Per-class epoch metrics are empty')
    for row in class_epoch_rows:
        if row.get('split') not in {'training', 'validation'}:
            raise SystemExit('Per-class epoch log contains an invalid split')
        if row.get('category') not in allowed_epoch_categories:
            raise SystemExit('Per-class epoch log contains a non-reporting category')
        for field in ('loss', 'loss_median', 'loss_p25', 'loss_p75', 'accuracy',
                      'precision', 'recall', 'f1'):
            value = float(row.get(field, 'nan'))
            if not math.isfinite(value) or value < 0 or (field in {'accuracy', 'precision', 'recall', 'f1'} and value > 1):
                raise SystemExit(f'Invalid {field} in per-class epoch log')

    # Confirm final independent test metrics, predictions, category quotas and split ratios.
    expected_test_categories = ['Cardboard', 'Electronics', 'Glass', 'Paper', 'Trash',
                                'Plastic Container', 'Aluminum Can']
    if test_metrics.get('categories') != expected_test_categories:
        raise SystemExit('Test metrics do not match the seven agreed reporting categories')
    if not isinstance(test_metrics.get('test_image_count'), int) or test_metrics['test_image_count'] < 1:
        raise SystemExit('Test metrics contain no independent test images')
    for key in ('accuracy', 'precision_macro', 'recall_macro', 'f1_macro',
                'auc_roc_macro_ovr', 'map_macro_ovr'):
        if test_metrics.get(key) is None:
            raise SystemExit(f'Missing required final test metric: {key}')
        number(test_metrics[key], f'test {key}')

    confusion = test_metrics.get('confusion_matrix')
    if (not isinstance(confusion, dict)
            or confusion.get('rows_actual') != expected_test_categories
            or confusion.get('columns_predicted') != expected_test_categories + ['Other model output']):
        raise SystemExit('Test confusion matrix has an invalid category layout')
    matrix = confusion.get('values')
    if (not isinstance(matrix, list) or len(matrix) != len(expected_test_categories)
            or any(not isinstance(row, list) or len(row) != len(expected_test_categories) + 1 for row in matrix)
            or sum(sum(int(value) for value in row) for row in matrix) != test_metrics['test_image_count']):
        raise SystemExit('Test confusion matrix counts do not match test_image_count')

    # Check the actual test predictions use reporting categories only and that
    # the sample counts match the stratified targets from source_manifest.json.
    with paths['test_predictions'].open(newline='', encoding='utf-8-sig') as stream:
        prediction_rows = list(csv.DictReader(stream))
    if len(prediction_rows) != test_metrics['test_image_count']:
        raise SystemExit('test_predictions.csv row count does not match test_image_count')
    observed = {label: 0 for label in expected_test_categories}
    correct = 0
    for row in prediction_rows:
        if row.get('actual_category') not in observed or row.get('predicted_category') not in expected_test_categories + ['Other model output']:
            raise SystemExit('Test predictions contain a non-reporting category')
        observed[row['actual_category']] += 1
        correct += int(row.get('correct', '0') == '1')
    if abs(correct / len(prediction_rows) - float(test_metrics['accuracy'])) > 1e-6:
        raise SystemExit('Test prediction outcomes disagree with reported accuracy')

    split_manifest = json.loads(paths['source_manifest'].read_text(encoding='utf-8'))
    split_summary = split_manifest.get('split_summary', {})
    internal_test = split_summary.get('test_actual_counts', {})
    internal_targets = split_summary.get('test_target_counts', {})
    evaluated_labels = {'aluminum_can', 'cardboard', 'electronics', 'battery', 'glass', 'paper',
                        'trash', 'plastic_container'}
    if set(internal_targets) != evaluated_labels or set(internal_test) != evaluated_labels:
        raise SystemExit('Per-category test targets do not match the agreed evaluated classes')
    per_class_splits = split_summary.get('per_class_split_counts', {})
    for label in evaluated_labels:
        target = int(internal_targets[label])
        actual = int(internal_test[label])
        tolerance = max(1, int(math.ceil(target * .05)))
        if abs(actual - target) > tolerance:
            raise SystemExit(f'Test sample count for {label} is outside the per-class 20% target tolerance: '
                             f'{actual} vs {target} (±{tolerance})')
        fractions = per_class_splits.get(label, {}).get('actual_fractions', {})
        for split_name, lower, upper in (('train', .55, .65), ('val', .15, .25), ('test', .15, .25)):
            value = float(fractions.get(split_name, -1))
            if not lower <= value <= upper:
                raise SystemExit(f'{label} {split_name} fraction {value:.4f} is outside the per-class split tolerance')
    expected_actual = {
        'Cardboard': int(internal_test.get('cardboard', 0)),
        'Electronics': int(internal_test.get('electronics', 0)) + int(internal_test.get('battery', 0)),
        'Glass': int(internal_test.get('glass', 0)),
        'Paper': int(internal_test.get('paper', 0)),
        'Trash': int(internal_test.get('trash', 0)),
        'Plastic Container': int(internal_test.get('plastic_container', 0)),
        'Aluminum Can': int(internal_test.get('aluminum_can', 0)),
    }
    if observed != expected_actual:
        raise SystemExit(f'Test reporting-category counts disagree with split manifest: {observed} vs {expected_actual}')
    per_category = test_metrics.get('per_category', {})
    if set(per_category) != set(expected_test_categories):
        raise SystemExit('Test per-category metrics are incomplete')
    for label in expected_test_categories:
        if int(per_category[label].get('support', -1)) != observed[label]:
            raise SystemExit(f'Test support for {label} disagrees with image-level predictions')

    selection = json.loads(paths['architecture_selection'].read_text(encoding='utf-8'))
    if selection.get('selected_architecture') != architecture or selection.get('test_used_for_selection') is not False:
        raise SystemExit('Architecture selection metadata is inconsistent or test leakage was reported')
    if not paths['epoch_metrics'].stat().st_size or not paths['epoch_image_metrics'].stat().st_size:
        raise SystemExit('Missing append-only per-epoch image/summary metrics')
    if not paths['candidate_comparison'].stat().st_size or not paths['report'].is_file() or not paths['workbook'].is_file():
        raise SystemExit('Missing architecture comparison, HTML report, or Excel workbook')

    # Check the real checkpoint tensors for its recorded architecture.
    state = torch.load(paths['model'], map_location='cpu', weights_only=True)
    from smartsort_ml.model_utils import build_model, supported_architectures
    if architecture not in supported_architectures():
        raise SystemExit(f'Unsupported checkpoint architecture: {architecture}')
    model, _weights = build_model(architecture, len(labels), pretrained=False)
    model.load_state_dict(state, strict=True)

    thresholds = [args.min_accuracy, args.min_macro_f1, args.min_glass_recall,
                  args.min_trash_recall, args.min_class_recall,
                  args.max_low_confidence_rate]
    if any(not math.isfinite(t) or not 0 <= t <= 1 for t in thresholds):
        raise SystemExit('All quality thresholds must be finite and in [0, 1]')
    gates = [
        ('Validation accuracy', acc, args.min_accuracy, '>='),
        ('Validation macro-F1', f1, args.min_macro_f1, '>='),
        ('Glass recall', recalls.get('Glass', 0), args.min_glass_recall, '>='),
        ('Trash recall', recalls.get('Trash', 0), args.min_trash_recall, '>='),
        ('Worst reporting-category recall', min(recalls.values()), args.min_class_recall, '>='),
        ('Below-50%-confidence validation image rate', low_confidence, args.max_low_confidence_rate, '<='),
    ]
    failed = [name for name, actual, minimum, direction in gates
              if (actual < minimum if direction == '>=' else actual > minimum)]
    approved = not failed
    previous = Path(args.previous)
    changed = not previous.is_file() or sha256_file(previous) != digest
    tag = 'smartsort-' + digest[:12]
    verdict = ('APPROVED for automated publication gate' if approved
               else 'REJECTED: quality gates unmet (normal review outcome)')
    print(f'Best validation epoch: {epoch}; architecture={architecture}; {verdict}')
    for name, actual, threshold, direction in gates:
        ok = name not in failed
        print(f'  {name}: {actual:.4f} (required {direction} {threshold:.4f}) -- '
              f'{"PASS" if ok else "FAIL"}')
    print(f'Checkpoint/source provenance verified; changed={changed}; release={tag}')
    if not approved:
        print('No publication. Valid candidate below quality thresholds.')

    append_github_file('GITHUB_OUTPUT', [
        f"approved={'true' if approved else 'false'}",
        f"changed={'true' if changed else 'false'}",
        f'tag={tag}', f'digest={digest}', f'source_commit={source_commit}',
        'failed_gates=' + ', '.join(failed),
    ])
    append_github_file('GITHUB_STEP_SUMMARY', [
        '## Smart Sort model review',
        f'**Result:** {verdict}',
        f'**Best validation epoch:** {epoch}  ',
        f'**Architecture:** {architecture}  ',
        f'**Internal outputs:** {len(labels)}  ',
        f'**Independent test accuracy:** {test_metrics["accuracy"]:.2%}  ',
        f'**Independent test macro-F1:** {test_metrics["f1_macro"]:.2%}  ',
        f'**Model digest:** `{digest}`  ',
        '', '| Quality metric | Actual | Required | Result |',
        '| --- | ---: | ---: | --- |',
        *[f'| {name} | {actual:.2%} | {direction} {threshold:.2%} | '
          f'{"PASS" if name not in failed else "REJECT"} |'
          for name, actual, threshold, direction in gates],
        '', 'Checkpoint structure, class order, source SHA256, and provenance were verified. '
        'This validation does not replace independent camera testing.',
    ])
    return approved


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', required=True)
    parser.add_argument('--previous', default='ml/artifacts/models/smart_sort_classifier/smart_sort_classifier.pth')
    parser.add_argument('--min-accuracy', type=float, default=.85)
    parser.add_argument('--min-macro-f1', type=float, default=.75)
    parser.add_argument('--min-glass-recall', type=float, default=.80)
    parser.add_argument('--min-trash-recall', type=float, default=.80)
    parser.add_argument('--min-class-recall', type=float, default=.50)
    parser.add_argument('--max-low-confidence-rate', type=float, default=.05)
    validate(parser.parse_args())
