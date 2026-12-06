import pytest
import torch
from PIL import Image
from torchvision import transforms

from smartsort_ml.model_utils import fit_temperature, make_tta_batch, select_class


CLASSES = ["aluminum_can", "paper", "plastic_container", "trash", "glass"]


def test_temperature_scaling_reduces_overconfident_validation_loss():
    logits = torch.tensor([[8.0, 0.0], [0.0, 8.0], [7.0, 1.0], [1.0, 7.0]])
    targets = torch.tensor([0, 1, 1, 0])

    temperature = fit_temperature(logits, targets)

    assert temperature > 1
    assert torch.nn.functional.cross_entropy(logits / temperature, targets) < \
        torch.nn.functional.cross_entropy(logits, targets)


@pytest.mark.parametrize("label", ["aluminum_can", "paper", "plastic_container"])
def test_confident_recyclable_predictions_are_kept(label):
    probabilities = torch.full((len(CLASSES),), 0.05)
    probabilities[CLASSES.index(label)] = 0.80

    selected, confidence = select_class(probabilities, CLASSES)

    assert selected == label
    assert confidence == pytest.approx(0.80)


@pytest.mark.parametrize("label", ["aluminum_can", "paper", "plastic_container"])
def test_borderline_recyclable_defaults_to_trash(label):
    probabilities = torch.full((len(CLASSES),), 0.05)
    probabilities[CLASSES.index(label)] = 0.70
    probabilities[CLASSES.index("trash")] = 0.15

    selected, confidence = select_class(probabilities, CLASSES)

    assert selected == "trash"
    assert confidence == pytest.approx(0.15)


@pytest.mark.parametrize(
    "probabilities",
    [
        [0.59, 0.10, 0.10, 0.11, 0.10],
        [0.50, 0.35, 0.05, 0.05, 0.05],
    ],
)
def test_low_confidence_or_narrow_margin_rejects_to_manual_check(probabilities):
    selected, confidence = select_class(torch.tensor(probabilities), CLASSES)

    assert selected is None
    assert confidence == pytest.approx(max(probabilities))


def test_non_recyclable_prediction_does_not_get_forced_to_trash():
    probabilities = torch.tensor([0.05, 0.05, 0.05, 0.70, 0.15])

    selected, _confidence = select_class(probabilities, CLASSES)

    assert selected == "trash"


def test_tta_batch_contains_original_flip_and_zoomed_views():
    image = Image.new("RGB", (20, 20))
    for x in range(4, 10):
        for y in range(20):
            image.putpixel((x, y), (255, 0, 0))
    preprocess = transforms.Compose([transforms.Resize((20, 20)), transforms.ToTensor()])
    batch = make_tta_batch(image, preprocess)

    assert tuple(batch.shape) == (3, 3, 20, 20)
    assert torch.equal(batch[1], torch.flip(batch[0], dims=[2]))
    assert not torch.equal(batch[2], batch[0])


@pytest.mark.parametrize(
    "logits,targets",
    [
        (torch.empty((0, 2)), torch.empty((0,), dtype=torch.long)),
        (torch.ones((2, 2)), torch.tensor([0])),
    ],
)
def test_temperature_fitting_rejects_invalid_validation_inputs(logits, targets):
    with pytest.raises(ValueError):
        fit_temperature(logits, targets)
