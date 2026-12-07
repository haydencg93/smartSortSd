"""Offline regression tests for the inference-only benchmark, no real model retraining."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import pytest
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate_downloaded_450 as eval450


def test_shape_classes():
    assert len(eval450.CLASSES) == 9
    assert 'plastic_bag' in eval450.CLASSES
    assert 'light_bulb' in eval450.CLASSES


def test_stat_calculations():
    rows = []
    for cls in eval450.CLASSES:
        for index in range(50):
            correct = (index < 43) if cls == 'battery' else True
            rows.append({'expected_material':cls, 'predicted_material': cls if correct else 'trash',
                         'correct':str(correct), 'confidence':'0.72','elapsed_ms':'17.2',
                         'exact_training_overlap':'False','near_training_overlap':'False','error':''})
    summary = eval450.stats(rows)
    assert summary['total'] == 450
    assert summary['correct'] == 443
    assert summary['accuracy'] == pytest.approx(443/450)
    assert summary['per_class']['battery']['correct'] == 43
    assert summary['per_class']['battery']['incorrect'] == 7
    assert summary['per_class']['battery']['accuracy'] == pytest.approx(.86)
    assert summary['per_class']['battery']['incorrect_fraction'] == pytest.approx(.14)
    assert summary['per_class']['trash']['accuracy'] == pytest.approx(1.0)
    assert summary['training_performed'] is False
    assert summary['disposal_routing_evaluated'] is False


def test_more_than_50_denominator():
    rows = [{'expected_material':c,'predicted_material':c,'correct': 'True', 'elapsed_ms':'1',
             'exact_training_overlap':'False','near_training_overlap':'False','error':''}
            for c in eval450.CLASSES for _ in range(50)]
    rows.append({'expected_material':'paper','predicted_material':'trash','correct':'False',
                 'elapsed_ms':'1','exact_training_overlap':'False','near_training_overlap':'False','error':''})
    summary=eval450.stats(rows)
    assert summary['per_class']['paper']['images_tested'] == 51
    assert summary['per_class']['paper']['incorrect'] == 1
    assert summary['per_class']['paper']['accuracy'] == pytest.approx(50/51)


def test_reject_empty_manifest(tmp_path):
    (tmp_path/'images').mkdir()
    with pytest.raises(ValueError,match='Missing manifest'):
        eval450.load_manifest(tmp_path/'manifest.csv',tmp_path/'images')


def test_reject_non_50_manifest(tmp_path):
    (tmp_path/'images'/'battery').mkdir(parents=True)
    (tmp_path/'images'/'battery'/'a.jpg').write_bytes(b'fake')
    with (tmp_path/'manifest.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['id','image','expected_material']);w.writeheader()
        w.writerow({'id':'T001','image':'battery/a.jpg','expected_material':'battery'})
    with pytest.raises(ValueError,match='at least 50'):
        eval450.load_manifest(tmp_path/'manifest.csv',tmp_path/'images')


def test_reject_mislabeled_folder(tmp_path):
    (tmp_path/'images'/'battery').mkdir(parents=True)
    (tmp_path/'images'/'battery'/'a.jpg').write_bytes(b'fake')
    with (tmp_path/'manifest.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['id','image','expected_material']);w.writeheader()
        w.writerow({'id':'T001','image':'battery/a.jpg','expected_material':'glass'})
    with pytest.raises(ValueError,match='disagree'):
        eval450.load_manifest(tmp_path/'manifest.csv',tmp_path/'images')


def test_index_works(tmp_path):
    file=tmp_path/'training_index.csv'
    with file.open('w',encoding='utf-8',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=['sha256','dhash','relative_path']);w.writeheader()
        w.writerow({'sha256':'a'*64,'dhash':'f'*16,'relative_path':'data/train/test.jpg'})
    exact,near=eval450.load_index(file)
    assert exact=={'a'*64}
    assert near==[int('f'*16,16)]


def test_index_invalid(tmp_path):
    f=tmp_path/'idx.csv'
    f.write_text('sha256,dhash,relative_path\nBAD,BAD,item.jpg\n')
    with pytest.raises(ValueError,match='no usable SHA256'):
        eval450.load_index(f)


def test_end_to_end_offline_450_images_and_resume(tmp_path, monkeypatch):
    from types import SimpleNamespace
    images=tmp_path/'heldout_450'/'images'
    images.mkdir(parents=True)
    manifest=tmp_path/'heldout_450'/'manifest.csv'
    with manifest.open('w',newline='',encoding='utf-8') as file:
        writer=csv.DictWriter(file,fieldnames=['id','image','expected_material','source_dataset','source_index','sha256'])
        writer.writeheader()
        num=0
        for c_idx,cls in enumerate(eval450.CLASSES):
            (images/cls).mkdir()
            for n in range(50):
                num+=1;fn=f'{cls}/test_{n:03d}.jpg'
                Image.new('RGB',(9,9),((c_idx*20)%255,n*5%255,40)).save(images/fn)
                writer.writerow({'id':f'T{num:04d}','image':fn,'expected_material':cls,'source_dataset':'simulated','source_index':str(n),'sha256':eval450.digest(images/fn)})
    checkpoint=tmp_path/'pretend.pth';checkpoint.write_bytes(b'mock weights; no training')
    monkeypatch.setattr(eval450,'load_model',lambda *args:('mock-model','mock-preprocess'))
    monkeypatch.setattr(eval450,'predict',lambda _m,_p,p,_d: ('trash',.75) if p.parent.name=='battery' and p.stem in {f'test_{i:03d}' for i in range(7)} else (p.parent.name,.92))
    output = tmp_path/'results_material_only'
    args=SimpleNamespace(root=tmp_path/'heldout_450',checkpoint=checkpoint,output=output,training_index=None,device='cpu',threads=2)
    eval450.run(args)
    out=output
    assert (out/'results.csv').is_file()
    assert (out/'SmartSort_450_Material_Only_Report.html').is_file()
    assert (out/'per_class_accuracy.csv').is_file()
    summary=json.loads((out/'summary.json').read_text())
    assert summary['total']==450 and summary['correct']==443
    with (out/'per_class_accuracy.csv').open() as f:
        per={r['class']:r for r in csv.DictReader(f)}
    assert per['battery']['accuracy_percent']=='86.0'
    assert per['battery']['incorrect_percent']=='14.0'
    assert per['battery']['incorrect']=='7'
    assert per['paper']['accuracy_percent']=='100.0'
    document=(out/'SmartSort_450_Material_Only_Report.html').read_text()
    assert '86.0% accuracy' in document and '14.0%' in document
    assert 'NOT human-reviewed' in document
    assert 'No training performed' in document
    # Resume checks existing results and doesn't rerun model inference.
    monkeypatch.setattr(eval450,'predict',lambda *_: (_ for _ in ()).throw(AssertionError('reran an image')))
    eval450.run(args)
    assert len(list(csv.DictReader((out/'results.csv').open())))==450
    # No new checkpoints or source images were written.
    assert checkpoint.read_bytes()==b'mock weights; no training'
    assert sum(1 for p in images.rglob('*.jpg'))==450


def test_policy_merge_counts_bags_as_trash_without_changing_raw():
    rows = [
        {'expected_material': 'plastic_bag', 'predicted_material': 'trash',
         'correct': 'False', 'elapsed_ms': '1', 'error': ''},
        {'expected_material': 'trash', 'predicted_material': 'plastic_bag',
         'correct': 'False', 'elapsed_ms': '1', 'error': ''},
        {'expected_material': 'plastic_container', 'predicted_material': 'glass',
         'correct': 'False', 'elapsed_ms': '1', 'error': ''},
    ]
    score = eval450.stats(rows)
    assert score['correct'] == 0  # original nine-class measurement still recorded
    assert score['merged_material']['correct'] == 2
    assert score['merged_material']['per_class']['trash']['images_tested'] == 2
    assert score['merged_material']['per_class']['trash']['correct'] == 2
    assert score['merged_material']['per_class']['plastic_container']['correct'] == 0
    assert 'plastic_bag' not in score['merged_material']['per_class']
    assert score['disposal_routing_evaluated'] is False


def test_uiowa_disposal_rules_and_danger_flags(tmp_path):
    d = {label: ('recycling' if label in ('paper','cardboard','plastic_container')
                 else 'landfill' if label in ('trash','plastic_bag','glass')
                 else 'manual_review' if label == 'light_bulb'
                 else 'special_disposal') for label in eval450.CLASSES}
    rules_file = tmp_path / 'uiowa.json'
    rules_file.write_text(json.dumps({'schema_version': 1, 'default_location': 'uiowa',
                                      'locations': {'uiowa': {'rules': {
                                          label: {'disposal': disposition}
                                          for label, disposition in d.items()}}}}))
    location, rules = eval450.load_disposal_rules(rules_file)
    rows = [
        {'expected_material':'plastic_bag', 'predicted_material':'trash',
         'correct':'False', 'elapsed_ms':'1', 'error':''},
        {'expected_material':'battery', 'predicted_material':'trash',
         'correct':'False', 'elapsed_ms':'1', 'error':''},
        {'expected_material':'plastic_container', 'predicted_material':'glass',
         'correct':'False', 'elapsed_ms':'1', 'error':''},
    ]
    result = eval450.stats(rows, rules, location)
    assert result['routing']['correct'] == 1
    assert result['routing']['safety_counts']['special_disposal_sent_to_regular_bin'] == 1
    assert result['routing']['safety_counts']['recyclable_sent_to_landfill'] == 1
    assert result['routing']['plastic_bag_expected_disposal'] == 'landfill'
    assert result['disposal_routing_evaluated'] is True
    assert result['merged_material']['correct'] == 1
    assert result['acceptance']['required_pass'] is False


def test_uiowa_missing_label_fails(tmp_path):
    f=tmp_path/'wrong.json'
    f.write_text(json.dumps({'schema_version':1,'default_location':'uiowa',
                             'locations':{'uiowa':{'rules':{'trash':{'disposal':'landfill'}}}}}))
    with pytest.raises(ValueError, match='battery'):
        eval450.load_disposal_rules(f)


def test_seven_category_grouping_counts_bags_and_batteries():
    rows = [
        {'expected_material':'plastic_bag','predicted_material':'trash','correct':'False','elapsed_ms':'1','error':''},
        {'expected_material':'trash','predicted_material':'plastic_bag','correct':'False','elapsed_ms':'1','error':''},
        {'expected_material':'battery','predicted_material':'electronics','correct':'False','elapsed_ms':'1','error':''},
        {'expected_material':'electronics','predicted_material':'battery','correct':'False','elapsed_ms':'1','error':''},
        {'expected_material':'plastic_container','predicted_material':'glass','correct':'False','elapsed_ms':'1','error':''},
    ]
    summary = eval450.stats(rows)
    assert summary['correct'] == 0
    assert summary['merged_material']['correct'] == 2
    group = summary['grouped_material']
    assert len(group['per_class']) == 7
    assert group['correct'] == 4
    assert group['corrected_by_merge'] == 4
    assert group['newly_correct_by_merge'] == {'plastic_bag_to_trash': 2, 'battery_to_electronics': 2}
    assert group['per_class']['trash']['correct'] == 2
    assert group['per_class']['electronics']['images_tested'] == 2
    assert group['per_class']['electronics']['correct'] == 2
    assert group['per_class']['plastic_container']['correct'] == 0
    assert 'battery' not in group['per_class']
    assert summary['acceptance_grouped']['required_pass'] is False


def test_battery_merge_does_not_override_routing_rules(tmp_path):
    rules = {c: {'disposal': 'special_disposal' if c == 'battery' else
                 'manual_review' if c == 'electronics' else 'landfill'} for c in eval450.CLASSES}
    path = tmp_path / 'rules.json'
    path.write_text(json.dumps({'schema_version':1,'default_location':'uiowa',
                                'locations':{'uiowa':{'rules':rules}}}),encoding='utf-8')
    location, routing = eval450.load_disposal_rules(path)
    rows=[{'expected_material':'battery','predicted_material':'electronics',
           'correct':'False','elapsed_ms':'1','error':''}]
    summary=eval450.stats(rows,routing,location)
    assert summary['grouped_material']['correct'] == 1
    assert summary['routing']['correct'] == 0  # distinct destinations remain distinct
    assert summary['routing']['per_class']['battery']['correct'] == 0


def test_seven_category_export_and_html(tmp_path):
    rows = [{'id':str(i),'image':f'battery/{i}.jpg','expected_material':'battery',
             'predicted_material':'electronics','correct':'False','confidence':'0.75',
             'elapsed_ms':'1','error':'','exact_training_overlap':'False',
             'near_training_overlap':'False'} for i in range(2)]
    summary=eval450.stats(rows)
    dest=tmp_path/'reports'
    dest.mkdir()
    eval450.write_summaries(rows,summary,tmp_path/'images',dest)
    assert (dest/'grouped_per_class_accuracy.csv').exists()
    assert (dest/'grouped_confusion_matrix.csv').exists()
    assert (dest/'grouped_acceptance.csv').exists()
    grouped=list(csv.DictReader((dest/'grouped_per_class_accuracy.csv').open()))
    electronics=next(row for row in grouped if row['class']=='electronics')
    assert electronics['correct']=='2' and electronics['images_tested']=='2'
    html=(dest/'SmartSort_450_Material_Only_Report.html').read_text(encoding='utf-8')
    assert 'Both proposed merges (7 reporting categories)' in html
    assert 'battery → electronics' in html
    assert 'Nine' not in summary['grouped_material']['description']


def test_rescore_reuses_predictions_and_thumbnails_without_weights(tmp_path):
    old=tmp_path/'old'
    old.mkdir()
    rows=[]
    num=0
    for cls in eval450.CLASSES:
        for _ in range(50):
            num+=1
            guess={'battery':'electronics','plastic_bag':'trash'}.get(cls,cls)
            rows.append({'id':f'T{num:04d}','image':f'{cls}/{num}.jpg',
                         'expected_material':cls,'predicted_material':guess,
                         'correct':str(guess==cls),'confidence':'0.8','elapsed_ms':'1',
                         'error':'','near_training_overlap':'False','exact_training_overlap':'False'})
    source=old/'results.csv'
    with source.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    thumbs=old/'thumbnails'
    thumbs.mkdir()
    Image.new('RGB',(32,32),(12,15,18)).save(thumbs/'T0001.jpg')
    out=tmp_path/'new'
    eval450.rescore_results(source,out,None)
    summary=json.loads((out/'summary.json').read_text())
    assert summary['correct']==350
    assert summary['merged_material']['correct']==400
    assert summary['grouped_material']['correct']==450
    assert summary['grouped_material']['corrected_by_merge']==100
    assert summary['rescore_only'] is True
    assert (out/'thumbnails'/'T0001.jpg').is_file()
    assert 'thumbnails/T0001.jpg' in (out/'SmartSort_450_Material_Only_Report.html').read_text()
    assert (out/'rescore_provenance.json').is_file()
    assert source.is_file() and source.read_bytes() == (out/'results.csv').read_bytes()
    with pytest.raises(ValueError,match='already exists'):
        eval450.rescore_results(source,out,None)


def test_rescore_rejects_inconsistent_csv(tmp_path):
    old=tmp_path/'bad.csv'
    old.write_text('id,image,expected_material,predicted_material,correct,elapsed_ms,error\nT1,battery/a.jpg,battery,electronics,True,1,\n')
    with pytest.raises(ValueError,match='Inconsistent original correctness'):
        eval450.rescore_results(old,tmp_path/'out',None)
