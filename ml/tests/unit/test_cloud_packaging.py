import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from cloud import build_kernel, kaggle_runner


ML_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = ML_ROOT.parent


def build_args(output, **overrides):
    values = {
        "repo_root": str(REPO_ROOT),
        "output": str(output),
        "owner": "example-owner",
        "dataset_slug": "private-prepared-data",
        "kernel_slug": "smart-sort-test",
        "mode": "prepared",
        "kernel_source": None,
        "min_epochs": 25,
        "max_epochs": 30,
        "batch_size": 8,
        "early_stop_patience": 10,
        "architectures": "mobilenet_v2,resnet18",
        "screen_epochs": 5,
        "finalists": 1,
        "fine_tune": False,
        "source_commit": "a" * 40,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_training_kernel_build_embeds_current_package_and_valid_metadata(tmp_path):
    output = tmp_path / "generated"

    build_kernel.build(build_args(output))

    script = (output / "smart_sort_kaggle.py").read_text(encoding="utf-8")
    compile(script, str(output / "smart_sort_kaggle.py"), "exec")
    metadata = json.loads((output / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert "smartsort_ml/app.py" in script
    assert "smartsort_ml/setup_data.py" in script
    assert metadata["dataset_sources"] == ["example-owner/private-prepared-data"]
    assert metadata["enable_gpu"] is True
    assert metadata["enable_internet"] is True


@pytest.mark.parametrize(
    "overrides",
    [
        {"owner": "owner with spaces"},
        {"min_epochs": 24},
        {"max_epochs": 51},
        {"architectures": "mobilenet_v2,mobilenet_v2"},
    ],
)
def test_training_kernel_builder_rejects_invalid_slugs_or_training_config(
    tmp_path, overrides
):
    with pytest.raises(SystemExit):
        build_kernel.build(build_args(tmp_path / "invalid", **overrides))


def test_kaggle_dataset_mount_resolves_owner_qualified_layout(tmp_path):
    mount = tmp_path / "datasets" / "example-owner" / "prepared"
    mount.mkdir(parents=True)

    assert kaggle_runner.resolve_dataset_mount(
        "example-owner/prepared", input_root=tmp_path
    ) == mount


def test_kaggle_dataset_mount_does_not_guess_when_dataset_is_missing(tmp_path):
    with pytest.raises(RuntimeError, match="not mounted"):
        kaggle_runner.resolve_dataset_mount(
            "example-owner/missing", input_root=tmp_path
        )
