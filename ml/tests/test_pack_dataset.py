from cloud.pack_dataset import collect_declared_licenses


def test_dataset_license_summary_flattens_inherited_provenance():
    sources = [
        {"license": "MIXED-PROVENANCE", "inherited_sources": [
            {"license": "CC0"},
            {"license": "CC-BY-4.0"},
            {"license": "MIT"},
            {"license": "CC-BY-NC-SA-4.0"},
        ]},
        {"license": "MIT", "inherited_sources": []},
    ]
    assert collect_declared_licenses(sources) == [
        "CC-BY-4.0", "CC-BY-NC-SA-4.0", "CC0", "MIT"
    ]
