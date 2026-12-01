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
    args=SimpleNamespace(root=tmp_path/'heldout_450',checkpoint=checkpoint,output=None,training_index=None,device='cpu',threads=2)
    eval450.run(args)
    out=tmp_path/'heldout_450'/'results_material_only'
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
