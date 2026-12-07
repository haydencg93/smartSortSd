import gc

import pytest
import torch

from smartsort_ml.model_utils import build_model, configure_fine_tuning, supported_architectures


@pytest.mark.parametrize("architecture", supported_architectures())
def test_every_supported_architecture_has_the_requested_output_count(architecture):
    model, weights = build_model(architecture, num_classes=7, pretrained=False)
    spec_size = 260 if architecture == "efficientnet_b2" else 224
    model.eval()
    with torch.inference_mode():
        output = model(torch.zeros(1, 3, spec_size, spec_size))
    assert tuple(output.shape) == (1, 7)
    backbone, head = configure_fine_tuning(model, architecture)
    assert head
    assert all(parameter.requires_grad for parameter in head)
    del model, output, backbone, head, weights
    gc.collect()
