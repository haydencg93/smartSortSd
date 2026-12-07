import torch
import pytest
from PIL import Image

from smartsort_ml import train_data


class PixelClassifier(torch.nn.Module):
    def forward(self, images):
        logits = torch.zeros((len(images), 3), device=images.device)
        dark = images[:, 0, 0, 0] < 0.5
        logits[dark, 0] = 5
        logits[~dark, 2] = 5
        return logits


def test_evaluate_epoch_aggregates_battery_into_partner_electronics_category():
    images = torch.stack((torch.zeros(3, 4, 4), torch.ones(3, 4, 4)))
    labels = torch.tensor([0, 2])
    paths = ("battery/photo-a.jpg", "glass/photo-b.jpg")
    loader = [(images, labels, paths)]

    summary, rows = train_data.evaluate_epoch(
        PixelClassifier(),
        folder=None,
        loader=loader,
        classes=["battery", "electronics", "glass"],
        device=torch.device("cpu"),
        architecture="test-model",
        epoch=3,
        split="validation",
    )

    assert summary["image_count"] == 2
    assert summary["accuracy"] == 1
    assert summary["accuracy_internal"] == 1
    assert summary["per_class"]["Electronics"]["support"] == 1
    assert rows[0]["actual_category"] == "Electronics"
    assert rows[0]["predicted_category"] == "Electronics"
    assert rows[0]["correct"] == 1
    assert rows[0]["image_id"] == "IMG-PHOTO-A"


def test_evaluate_epoch_rejects_an_empty_split():
    with pytest.raises(ValueError, match="validation split is empty"):
        train_data.evaluate_epoch(
            PixelClassifier(),
            folder=None,
            loader=[],
            classes=["battery", "electronics", "glass"],
            device=torch.device("cpu"),
            architecture="test-model",
            epoch=1,
            split="validation",
        )


def test_load_imagefolder_reindexes_known_classes_to_training_order(tmp_path):
    for label in ("glass", "battery"):
        folder = tmp_path / label
        folder.mkdir()
        Image.new("RGB", (4, 4)).save(folder / "example.png")

    dataset = train_data.load_imagefolder(
        tmp_path, transform=None, classes=["battery", "glass"]
    )

    assert dataset.classes == ["battery", "glass"]
    assert dataset.class_to_idx == {"battery": 0, "glass": 1}
    assert sorted(dataset.targets) == [0, 1]


def test_load_imagefolder_rejects_unknown_labels_and_missing_required_splits(tmp_path):
    unknown = tmp_path / "unknown"
    unknown.mkdir()
    Image.new("RGB", (4, 4)).save(unknown / "example.png")
    with pytest.raises(ValueError, match="unknown"):
        train_data.load_imagefolder(
            tmp_path, transform=None, classes=["battery", "glass"]
        )

    missing = tmp_path / "missing"
    assert train_data.load_imagefolder(
        missing, transform=None, classes=["battery", "glass"], required=False
    ) is None
    with pytest.raises(FileNotFoundError, match="Missing split"):
        train_data.load_imagefolder(
            missing, transform=None, classes=["battery", "glass"]
        )
