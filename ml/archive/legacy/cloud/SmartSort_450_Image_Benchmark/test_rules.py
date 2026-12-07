"""Synthetic regression tests for the 450-image / 9-class independent benchmark.

All pictures/results below are GENERATED TEST FIXTURES, never real model performance.
"""
import csv
import hashlib
import importlib.util
import json
import random
import sys
from collections import Counter
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import benchmark as b
import prepare_neoavara as prepare
import autofill_manifest as suggest
import hash_training as indexer


@pytest.fixture(scope='module')
def scene(tmp_path_factory):
    root = tmp_path_factory.mktemp('benchmark450')
    images = root / 'images'
    images.mkdir()
    rows = []
    rng = random.Random(2060)
    for cls in b.CLASSES:
        folder = images / cls
        folder.mkdir()
        for i in range(50):
            # Unique synthetic pixels — never interpreted as genuine waste images.
            im = Image.frombytes('RGB', (12,12), rng.randbytes(12*12*3))
            p = folder / f'{i:03d}.png'
            im.save(p)
            rows.append({'id': f'T{len(rows)+1:04d}', 'image':p.relative_to(images).as_posix(),
                'expected_material':cls, 'expected_bin':'manual_review', 'reviewed':'yes',
                'reviewer':'synthetic-fixture-author', 'rule_source':'fixture://not-real-policy',
                'notes':'SYNTHETIC. Unit testing manifest behavior only.',
                'source_dataset':'independent-test-fixture', 'source_index':str(i),
                'sha256':b.sha256_file(p)})
    manifest = root/'manifest.csv'
    with manifest.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=b.HEADERS);w.writeheader();w.writerows(rows)
    rules = root/'uiowa.json'
    rules.write_text(json.dumps({'schema_version':1,'locations':{'uiowa':{
        'rules':{c:{'disposal':'manual_review'} for c in b.CLASSES}}}}))
    # Valid, harmless index content (one fake training entry).
    training = [{'sha256':'0'*64, 'dhash':'0123456789abcdef', 'path':'train/fixture.png'}]
    return root, images, rows, manifest, rules, training


def manifest_copy(scene, tmp_path, mutate):
    _, images, rows, _, _, _ = scene
    copied = [dict(r) for r in rows]
    mutate(copied)
    output = tmp_path/'manifest.csv'
    with output.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=b.HEADERS);w.writeheader();w.writerows(copied)
    return output


def test_taxonomy_is_exact_nine_classes():
    assert len(b.CLASSES)==9
    assert set(b.CLASSES)=={'battery','cardboard','electronics','glass','light_bulb','paper','plastic_bag','plastic_container','trash'}


def test_minimum_450_and_50_every_class(scene):
    _, images, _, manifest, _, training = scene
    rows=b.read_manifest(manifest,images,training)
    assert len(rows)==450
    assert set(Counter(x['expected_material'] for x in rows).values())=={50}


def test_49_images_fails(scene,tmp_path):
    _, images, _, _, _, training=scene
    m=manifest_copy(scene,tmp_path,lambda rows: rows.pop())
    with pytest.raises(ValueError,match='at least 50'):
        b.read_manifest(m,images,training)


def test_requires_human_review(scene,tmp_path):
    _, images, _, _, _, training=scene
    m=manifest_copy(scene,tmp_path,lambda rows: rows[0].update(reviewed='auto'))
    with pytest.raises(ValueError,match='human-reviewed'):
        b.read_manifest(m,images,training)


def test_rejects_unverified_bin(scene,tmp_path):
    _, images, _, _, _, training=scene
    m=manifest_copy(scene,tmp_path,lambda rows: rows[0].update(expected_bin=''))
    with pytest.raises(ValueError,match='expected_bin'):
        b.read_manifest(m,images,training)


def test_rejects_extra_material(scene,tmp_path):
    _, images, _, _, _, training=scene
    m=manifest_copy(scene,tmp_path,lambda rows: rows[0].update(expected_material='metal'))
    with pytest.raises(ValueError,match='unknown material'):
        b.read_manifest(m,images,training)


def test_rejects_known_training_source(scene,tmp_path):
    _, images, _, _, _, training=scene
    m=manifest_copy(scene,tmp_path,lambda rows: rows[0].update(source_dataset='TrashNet++'))
    with pytest.raises(ValueError,match='training source'):
        b.read_manifest(m,images,training)


def test_rejects_hash_mismatch(scene,tmp_path):
    _, images, _, _, _, training=scene
    m=manifest_copy(scene,tmp_path,lambda rows: rows[0].update(sha256='0'*64))
    with pytest.raises(ValueError,match='file hash differs'):
        b.read_manifest(m,images,training)


def test_rejects_duplicate_benchmark_image(scene,tmp_path):
    _, images, _, _, _, training=scene
    def update(rows):
        rows[1]['image'] = rows[0]['image']
        rows[1]['sha256'] = rows[0]['sha256']
    m=manifest_copy(scene,tmp_path,update)
    with pytest.raises(ValueError,match='duplicate benchmark'):
        b.read_manifest(m,images,training)


def test_rejects_exact_train_val_overlap(scene,tmp_path):
    _, images, rows, _, _, training=scene
    with pytest.raises(ValueError,match='exact image overlap'):
        b.read_manifest(scene[3],images,[{'sha256':rows[0]['sha256'],'dhash':'','path':'train/0.png'}])


def test_rejects_near_duplicate_train_val_overlap(scene):
    _, images, rows, manifest, _, training=scene
    index=[{'sha256':'f'*64,'dhash':b.image_dhash(images/rows[0]['image']), 'path':'val/other.png'}]
    with pytest.raises(ValueError,match='possible training/validation near-duplicate'):
        b.read_manifest(manifest,images,index)


def test_rejects_traversal(scene,tmp_path):
    _, images, _, _, _, training=scene
    m=manifest_copy(scene,tmp_path,lambda rows: rows[0].update(image='../secret.png'))
    with pytest.raises(ValueError,match='unsafe image path'):
        b.read_manifest(m,images,training)


def test_policy_uses_actual_rules_file(scene):
    assert b.load_policy(scene[4]) == {c:'manual_review' for c in b.CLASSES}


def test_policy_fails_when_class_missing(scene,tmp_path):
    doc=json.loads(scene[4].read_text())
    del doc['locations']['uiowa']['rules']['battery']
    p=tmp_path/'rules.json';p.write_text(json.dumps(doc))
    with pytest.raises(ValueError,match='battery'):
        b.load_policy(p)


@pytest.mark.parametrize('material,pred,route,expected_bin,confidence,ms,expected',[
    ('paper','paper','recycling','recycling',.9,100,'Passed (Fully)'),
    ('paper','paper','recycling','recycling',.74,100,'Passed (w/ Concern)'),
    ('paper','paper','recycling','recycling',.9,2501,'Passed (w/ Concern)'),
    ('paper','glass','landfill','recycling',.99,1,'Failed'),
    ('paper','paper','landfill','recycling',.99,1,'Failed'),
    ('trash','trash','landfill','landfill',.75,2500,'Passed (Fully)'),
])
def test_decision_categories(material,pred,route,expected_bin,confidence,ms,expected):
    assert b.decide(pred,material,route,expected_bin,confidence,ms)[0] == expected


def test_new_report_has_all_nine_classes_and_filter(scene,tmp_path):
    rows=[]
    for i,row in enumerate(scene[2]):
        rows.append({**row, 'predicted_material':row['expected_material'], 'predicted_bin':'manual_review',
                     'confidence':0.9, 'elapsed_ms':30., 'status':'Passed (Fully)', 'reason':''})
    metrics=b.summarize(rows,b.load_policy(scene[4]),'synthetic-checkpoint-not-real','cpu')
    assert metrics['total']==450 and metrics['macro_f1']==1 and metrics['uiowa_disposal_accuracy']==1
    assert all(metrics['per_class'][cls]['support']==50 for cls in b.CLASSES)
    out=tmp_path/'report.html'
    b.render_report(rows,metrics,scene[1],out)
    text=out.read_text()
    assert 'Independent 450-image benchmark' in text
    for cls in b.CLASSES:
        assert f'value="{cls}"' in text
    assert 'synthetic-checkpoint-not-real' in text


def test_prepare_creates_pending_not_certified_manifest(scene,tmp_path):
    new=tmp_path/'manifest.csv'
    prepare.prepare(scene[1],new,'independent-camera-fixture')
    with new.open(newline='',encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==450
    assert all(x['reviewed']=='pending' and not x['expected_bin'] for x in rows)
    with pytest.raises(FileExistsError):
        prepare.prepare(scene[1],new,'independent-camera-fixture')


def test_suggestions_never_overwrite_ground_truth(scene,tmp_path):
    manifest=manifest_copy(scene,tmp_path,lambda rows: rows[0].update(expected_bin='landfill'))
    suggest.add_suggestions(manifest,scene[4])
    with manifest.open(newline='',encoding='utf-8') as f:
        originals=list(csv.DictReader(f))
    assert originals[0]['expected_bin']=='landfill'
    result=tmp_path/'manifest_suggestions.csv'
    with result.open(newline='',encoding='utf-8') as f:
        suggestions=list(csv.DictReader(f))
    assert suggestions[0]['expected_bin']=='landfill'
    assert suggestions[0]['suggested_bin_DO_NOT_COPY_BLINDLY']=='manual_review'


def test_training_hash_index_has_train_and_val(scene,tmp_path):
    images=scene[1]
    train=tmp_path/'train'; val=tmp_path/'val'
    for root in [train,val]:
        (root/'paper').mkdir(parents=True)
    import shutil
    shutil.copy2(images/'paper'/'000.png',train/'paper'/'one.png')
    shutil.copy2(images/'glass'/'000.png',val/'paper'/'two.png')
    out=tmp_path/'training_index.csv'
    indexer.build(train,val,out)
    records=b.load_training_index(out)
    assert len(records)==2 and {'train','val'}=={r['path'].split('/')[0] for r in records}


def test_strict_checkpoint_sidecar(scene,tmp_path):
    checkpoint=tmp_path/'model.pth'
    checkpoint.write_bytes(b'only a synthetic fixture; no actual model')
    checkpoint.with_suffix('.classes.json').write_text(json.dumps({'classes':list(b.CLASSES)}))
    assert b.load_checkpoint_classes(checkpoint)==list(b.CLASSES)
    checkpoint.with_suffix('.classes.json').write_text(json.dumps({'classes':list(b.CLASSES)[:-1]}))
    with pytest.raises(ValueError,match='all 9'):
        b.load_checkpoint_classes(checkpoint)


def test_report_only_requires_measured_saved_results(scene,tmp_path):
    args=type('Args',(),{'output':tmp_path,'images':scene[1]})()
    with pytest.raises(ValueError,match='existing results'):
        b.report_from_saved(args)


def test_more_than_450_is_allowed(scene, tmp_path):
    _, images, _, _, _, training = scene
    # An extra distinct photo of an already represented class is valid.
    from PIL import Image
    extra_path = images / 'battery' / 'more.png'
    rng = random.Random(654321)
    Image.frombytes('RGB', (12,12), rng.randbytes(12*12*3)).save(extra_path)
    def add(rows):
        r = dict(rows[0])
        r.update(id='EXTRA1', image='battery/more.png', sha256=b.sha256_file(extra_path))
        rows.append(r)
    m = manifest_copy(scene,tmp_path,add)
    checked = b.read_manifest(m,images,training)
    assert len(checked)==451
    assert Counter(r['expected_material'] for r in checked)['battery']==51


def test_validate_only_cli_checks_450_without_writing_results(scene,tmp_path):
    checkpoint = tmp_path / 'model.pth'
    checkpoint.write_bytes(b'SYNTHETIC DO NOT TREAT AS A MODEL')
    checkpoint.with_suffix('.classes.json').write_text(json.dumps({'classes':list(b.CLASSES)}))
    index = tmp_path / 'training_index.csv'
    with index.open('w',newline='',encoding='utf-8') as f:
        w = csv.DictWriter(f,fieldnames=['sha256','dhash','relative_path'])
        w.writeheader()
        w.writerow({'sha256':'0'*64,'dhash':'0123456789abcdef','relative_path':'train/synthetic.png'})
    out = tmp_path / 'no_results_expected'
    b.main(['--manifest',str(scene[3]),'--images',str(scene[1]),
            '--checkpoint',str(checkpoint),'--rules',str(scene[4]),
            '--training-index',str(index),'--output',str(out),'--validate-only'])
    assert not out.exists()


def synthetic_scored_rows(scene):
    """Fake predictions solely for checking per-class math and HTML, not model results."""
    rows = []
    for row in scene[2]:
        result = dict(row)
        result.update(predicted_material=row['expected_material'],
                      predicted_bin='manual_review', confidence=.85,
                      elapsed_ms=30.0)
        rows.append(result)
    battery = [r for r in rows if r['expected_material'] == 'battery']
    for row in battery[:7]:
        row['predicted_material'] = 'trash'  # incorrect material, correct route
    for row in battery[7:11]:
        row['predicted_bin'] = 'landfill'  # correct material, incorrect route
    for row in rows:
        row['status'], row['reason'] = b.decide(
            row['predicted_material'], row['expected_material'],
            row['predicted_bin'], row['expected_bin'], row['confidence'],
            row['elapsed_ms'])
    return rows


def test_each_class_has_exact_correct_incorrect_percentage(scene):
    rows = synthetic_scored_rows(scene)
    m = b.summarize(rows, {}, 'SYNTHETIC, NOT A REAL CHECKPOINT', 'cpu')
    battery = m['per_class']['battery']
    assert battery['support'] == 50
    assert battery['correct'] == 43
    assert battery['incorrect'] == 7
    assert battery['accuracy'] == pytest.approx(.86)
    assert battery['correct_percentage'] == pytest.approx(86)
    assert battery['incorrect_percentage'] == pytest.approx(14)
    assert battery['routing_correct'] == 46
    assert battery['routing_accuracy'] == pytest.approx(.92)
    assert battery['both_correct'] == 39
    assert battery['both_accuracy'] == pytest.approx(.78)
    assert battery['recall'] == battery['accuracy']
    assert m['material_accuracy'] == pytest.approx((450-7)/450)
    assert m['uiowa_disposal_accuracy'] == pytest.approx((450-4)/450)
    assert m['both_correct_accuracy'] == pytest.approx((450-11)/450)
    for cls in b.CLASSES:
        c = m['per_class'][cls]
        assert c['correct'] + c['incorrect'] == c['support']
        assert c['correct_percentage'] + c['incorrect_percentage'] == pytest.approx(100)
    assert m['schema_version'] == 3


def test_html_contains_per_class_correct_incorrect_and_denominators(scene, tmp_path):
    rows = synthetic_scored_rows(scene)
    metrics = b.summarize(rows, {}, 'SYNTHETIC CHECKPOINT — NOT REAL RESULTS', 'cpu')
    out = tmp_path / 'report.html'
    b.render_report(rows, metrics, scene[1], out)
    text = out.read_text(encoding='utf-8')
    assert 'Accuracy and correct vs incorrect' in text
    assert '<strong>43 / 50</strong> correct' in text
    assert '<strong>7 / 50</strong> incorrect' in text
    assert 'Correct: 86.0%' in text
    assert 'Incorrect: 14.0%' in text
    assert 'UIowa routing: 92.0%' in text
    assert 'Material + routing: 78.0%' in text
    assert '<strong>50 / 50</strong> correct' in text
    assert 'Correct: 100.0%' in text
    assert text.count('class="classcard"') == 9
    assert 'Material accuracy / recall' in text
    for label in b.CLASSES:
        assert f'data-class="{label}"' in text
    assert 'SYNTHETIC CHECKPOINT' in text


def test_class_totals_with_more_than_fifty_and_missing_predictions(scene):
    rows = []
    for label in b.CLASSES:
        for n in range(50):
            rows.append({'expected_material': label,
                         'predicted_material': label,
                         'expected_bin': 'manual_review',
                         'predicted_bin': 'manual_review'})
    rows.append({'expected_material': 'battery', 'predicted_material': 'ERROR',
                 'expected_bin': 'manual_review', 'predicted_bin': 'ERROR'})
    breakdown = b.per_class_breakdown(rows)
    battery = breakdown['battery']
    assert battery['support'] == 51
    assert battery['correct'] == 50
    assert battery['incorrect'] == 1
    assert battery['correct_percentage'] == pytest.approx(50/51*100)
    assert battery['incorrect_percentage'] == pytest.approx(1/51*100)
    assert battery['routing_incorrect'] == 1
    assert battery['both_incorrect'] == 1


def test_per_class_csv_export_can_be_reopened(scene, tmp_path):
    metrics = b.summarize(synthetic_scored_rows(scene), {}, 'SYNTHETIC', 'cpu')
    csv_path = tmp_path / 'per_class_accuracy.csv'
    b.write_per_class_csv(metrics['per_class'], csv_path)
    with csv_path.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 9
    assert [x['class'] for x in rows] == list(b.CLASSES)
    battery = rows[0]
    assert battery['images_tested'] == '50'
    assert battery['material_correct'] == '43'
    assert battery['material_incorrect'] == '7'
    assert float(battery['correct_percentage']) == pytest.approx(86.)
    assert float(battery['incorrect_percentage']) == pytest.approx(14.)
    assert battery['routing_correct'] == '46'
    assert battery['both_correct'] == '39'


def test_report_from_saved_results_recomputes_old_style_class_breakdown(scene, tmp_path):
    """Old saved CSV and JSON can be rerendered without a second inference run."""
    rows = synthetic_scored_rows(scene)
    old = b.summarize(rows, {}, 'SYNTHETIC NOT A REAL MODEL', 'cpu')
    for label in b.CLASSES:
        old['per_class'][label] = {k: old['per_class'][label][k] for k in
                                   ('support', 'correct', 'precision', 'recall', 'f1')}
    csv_path = tmp_path / 'results.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (tmp_path / 'summary.json').write_text(json.dumps(old), encoding='utf-8')
    args = type('Args', (), {'output': tmp_path, 'images': scene[1]})()
    b.report_from_saved(args)
    html_report = (tmp_path / 'SmartSort_450_Image_Report.html').read_text(encoding='utf-8')
    assert 'Correct: 86.0%' in html_report
    assert 'Incorrect: 14.0%' in html_report
    assert (tmp_path / 'per_class_accuracy.csv').is_file()


def test_report_rejects_stored_incorrect_class_count(scene, tmp_path):
    rows = synthetic_scored_rows(scene)
    summary = b.summarize(rows, {}, 'SYNTHETIC', 'cpu')
    summary['per_class']['battery']['correct'] = 44
    with pytest.raises(ValueError, match='disagree'):
        b.render_report(rows, summary, scene[1], tmp_path / 'bad.html')
    assert not (tmp_path / 'bad.html').exists()


def test_report_rejects_unknown_ground_truth_class():
    rows = [{'expected_material': 'unknown_material', 'predicted_material': 'trash',
             'expected_bin': 'landfill', 'predicted_bin': 'landfill'}]
    with pytest.raises(ValueError, match='Unknown expected material'):
        b.per_class_breakdown(rows)


def test_pending_report_shows_nine_classes_without_fabricated_accuracy(tmp_path):
    import create_pending_dashboard as pending
    out = tmp_path / 'pending.html'
    pending.create(out)
    content = out.read_text(encoding='utf-8')
    assert content.count('<th scope="row">') == 9
    assert 'Correct / tested' in content
    assert 'Incorrect / tested' in content
    assert 'Correct %' in content
    assert 'Incorrect %' in content
    assert 'Material accuracy' in content
    assert content.count('Pending</td>') == 45
    with pytest.raises(FileExistsError):
        pending.create(out)


def test_html_uses_actual_class_denominator_when_more_than_50(scene, tmp_path):
    scored = synthetic_scored_rows(scene)
    additional = dict(scored[0])
    additional.update(id='EXTRA_51', predicted_material='battery',
                      predicted_bin='manual_review', status='Passed (Fully)', reason='')
    scored.append(additional)
    metrics = b.summarize(scored, {}, 'SYNTHETIC — NOT A REAL CHECKPOINT', 'cpu')
    out = tmp_path / 'extra.html'
    b.render_report(scored, metrics, scene[1], out)
    page = out.read_text(encoding='utf-8')
    assert '<strong>44 / 51</strong> correct' in page
    assert '<strong>7 / 51</strong> incorrect' in page
    assert 'Correct: 86.3%' in page
    assert 'Incorrect: 13.7%' in page
    assert metrics['per_class']['battery']['support'] == 51
