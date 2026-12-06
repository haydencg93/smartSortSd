"""Offline tests for public-candidate downloader; no web or actual data downloads."""
import csv
import io
import sys
import types
from collections import Counter
from pathlib import Path

import pytest
from PIL import Image

from download_public_450 import (
    Collector, CLASSES, HF_GARBAGE, HF_SPECIAL, HF_MAP, label_from_feature,
    normalize_label, trashbox_class,
)


@pytest.mark.parametrize('raw, expected', [
    ('E-waste', 'e waste'), ('light bulbs', 'light bulbs'),
    ('cardboard', 'cardboard'), (' Plastic bags ', 'plastic bags'),
])
def test_normalization(raw, expected):
    assert normalize_label(raw) == expected


@pytest.mark.parametrize('path, expected', [
    ('TrashBox_train_dataset_subfolders/Plastic/Plastic Bags/0001.jpg', 'plastic_bag'),
    ('TrashBox_testandvalid_dataset_subfolders/Plastic/Plastic Containers/1.png', 'plastic_container'),
    ('TrashBox_train_dataset_subfolders/Paper/Paper Bags/0001.jpg', None),
    ('TrashBox_train_dataset_subfolders/Plastic/Plastic Bottle/0001.jpg', None),
    ('TrashBox_train_set/Plastic Bags/0001.jpg', None),
])
def test_trashbox_subclass_filter(path, expected):
    assert trashbox_class(path) == expected


def test_source_mapping_is_exact():
    assert HF_MAP[HF_SPECIAL] == {
        'battery waste': 'battery', 'e waste': 'electronics',
        'light bulbs': 'light_bulb', 'glass waste': 'glass'}
    assert HF_MAP[HF_GARBAGE] == {'cardboard': 'cardboard', 'paper': 'paper', 'trash': 'trash'}
    assert label_from_feature(None, 'E-waste') == 'e waste'


def test_missing_training_index_is_rejected(tmp_path):
    with pytest.raises(ValueError, match='required'):
        Collector(tmp_path / 'heldout_450', 50, tmp_path / 'missing.csv')


def test_candidate_collection_provenance_and_review_gate(tmp_path):
    # Synthetic random images simulate a full 450-image download. The real public
    # dataset content/network aren't accessible in this environment.
    import random
    rng = random.Random(2026)
    out = tmp_path / 'heldout_450'
    collector = Collector(out, 50)
    for cls in CLASSES:
        for k in range(50):
            raw = bytes(rng.getrandbits(8) for _ in range(96 * 96 * 3))
            image = Image.frombytes('RGB', (96, 96), raw)
            bio = io.BytesIO()
            image.save(bio, format='JPEG', quality=92)
            assert collector.add(cls, bio.getvalue(), 'synthetic-offline-source',
                                 'test', str(k), cls, 'https://example.invalid')
    collector.finish()
    with (out / 'manifest.csv').open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 450
    assert Counter(r['expected_material'] for r in rows) == {c: 50 for c in CLASSES}
    assert {r['reviewed'] for r in rows} == {'pending'}
    assert {r['expected_bin'] for r in rows} == {''}
    assert {r['source_dataset'] for r in rows} == {'synthetic-offline-source'}
    assert sum(1 for _ in (out / 'public_sources.csv').open()) == 451
    from benchmark import read_manifest
    with pytest.raises(ValueError, match='expected_bin|human-reviewed'):
        read_manifest(out / 'manifest.csv', out / 'images',
                      [{'sha256': 'f' * 64, 'dhash': '', 'path': ''}])
    with pytest.raises(FileExistsError, match='manifest already exists'):
        Collector(out, 50)


def test_duplicate_candidate_rejected(tmp_path):
    collector = Collector(tmp_path / 'heldout_450', 50)
    im = Image.new('RGB', (96, 96), (250, 50, 30))
    b = io.BytesIO()
    im.save(b, format='JPEG')
    assert collector.add('battery', b.getvalue(), 'fake', 'test', 'one', 'battery', 'https://example.invalid')
    assert not collector.add('battery', b.getvalue(), 'fake', 'test', 'two', 'battery', 'https://example.invalid')
    assert collector.counts()['battery'] == 1


def test_not_enough_images_cannot_create_manifest(tmp_path):
    collector = Collector(tmp_path / 'heldout_450', 50)
    with pytest.raises(RuntimeError, match='NOT READY'):
        collector.finish()
    assert not collector.manifest.exists()


def test_viewer_label_decoding_and_invalid_metadata():
    features = [{'name': 'label', 'type': {'_type': 'ClassLabel',
                                         'names': ['Battery', 'Cardboard', 'Paper', 'Trash']}}]
    assert Collector.viewer_label(features, 1) == 'cardboard'
    assert Collector.viewer_label(features, 'Plastic Bags') == 'plastic bags'
    assert Collector.viewer_label([{'name': 'label', 'type': {'names': {'0': 'Trash'}}}], 0) == 'trash'
    with pytest.raises(ValueError, match='Cannot decode'):
        Collector.viewer_label(features, 88)


def test_viewer_downloads_only_relevant_images_without_hf_streaming(tmp_path, monkeypatch):
    """Three small fake metadata pages: only cardboard and paper need downloads."""
    import download_public_450 as impl
    from PIL import Image
    import random
    calls = []
    labels = ['Cardboard', 'Paper', 'Trash', 'Battery']
    rows = [
        {'row_idx': idx, 'row': {'label': label_id,
                                'image': {'src': f'https://datasets-server.huggingface.co/cached-assets/fake/{idx}.jpg'}}}
        for idx, label_id in enumerate([0, 3, 1, 0])
    ]
    page = {'num_rows_total': 4,
            'features': [{'name': 'label', 'type': {'_type': 'ClassLabel', 'names': labels}}],
            'rows': rows}

    def fake_page(name, split, offset, length=100):
        calls.append(('page', name, split, offset))
        return page

    def fake_download(url, retries=2):
        idx = int(url.rsplit('/', 1)[-1].split('.')[0])
        calls.append(('image', idx))
        rng = random.Random(idx+10)
        data = bytes(rng.getrandbits(8) for _ in range(96*96*3))
        image = Image.frombytes('RGB', (96, 96), data)
        b = io.BytesIO()
        image.save(b, format='JPEG')
        return b.getvalue()

    monkeypatch.setattr(Collector, 'viewer_page', staticmethod(fake_page))
    monkeypatch.setattr(impl, 'download', fake_download)
    collector = Collector(tmp_path / 'heldout_450', 50)
    collector.from_huggingface(HF_GARBAGE, ('train',))
    assert collector.counts() == {'cardboard': 2, 'paper': 1}
    assert [x for x in calls if x[0] == 'image'] == [('image', 0), ('image', 2), ('image', 3)]
    assert all(x[0] != 'load_dataset' for x in calls)
    with collector.ledger.open(newline='', encoding='utf-8') as f:
        records = list(csv.DictReader(f))
    assert {r['source_index'] for r in records} == {'0', '2', '3'}


def test_viewer_resume_from_provenance_no_duplicate_images(tmp_path, monkeypatch):
    import download_public_450 as impl
    first = Collector(tmp_path / 'heldout_450', 50)
    image = Image.new('RGB', (96, 96), '#00ff00')
    buffer = io.BytesIO(); image.save(buffer, 'JPEG')
    assert first.add('cardboard', buffer.getvalue(), HF_GARBAGE, 'train', '1',
                     'cardboard', 'https://example.invalid/1')
    resumed = Collector(tmp_path / 'heldout_450', 50)
    assert resumed.counts()['cardboard'] == 1
    assert not resumed.add('cardboard', buffer.getvalue(), HF_GARBAGE, 'train', '1',
                           'cardboard', 'https://example.invalid/1')
