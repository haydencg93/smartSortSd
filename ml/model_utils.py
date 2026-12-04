"""Architecture-neutral TorchVision model factory for Smart Sort.

Supported architectures are intentionally CPU-deployable or practical to
benchmark on CPU. Their ImageNet weights are used only as initialization; all
reported project accuracy must come from Smart Sort's held-out data.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch.nn as nn
from torchvision import models, transforms


@dataclass(frozen=True)
class ArchitectureSpec:
    name: str
    weights_enum: Any
    builder: Any
    head_path: str
    image_size: int = 224


SPECS = {
    "mobilenet_v2": ArchitectureSpec("mobilenet_v2", models.MobileNet_V2_Weights,
                                      models.mobilenet_v2, "classifier.1", 224),
    "mobilenet_v3_large": ArchitectureSpec("mobilenet_v3_large", models.MobileNet_V3_Large_Weights,
                                            models.mobilenet_v3_large, "classifier.3", 224),
    "mobilenet_v3_small": ArchitectureSpec("mobilenet_v3_small", models.MobileNet_V3_Small_Weights,
                                            models.mobilenet_v3_small, "classifier.3", 224),
    "efficientnet_b0": ArchitectureSpec("efficientnet_b0", models.EfficientNet_B0_Weights,
                                         models.efficientnet_b0, "classifier.1", 224),
    "efficientnet_b2": ArchitectureSpec("efficientnet_b2", models.EfficientNet_B2_Weights,
                                         models.efficientnet_b2, "classifier.1", 260),
    "regnet_x_400mf": ArchitectureSpec("regnet_x_400mf", models.RegNet_X_400MF_Weights,
                                        models.regnet_x_400mf, "fc", 224),
    "resnet18": ArchitectureSpec("resnet18", models.ResNet18_Weights,
                                  models.resnet18, "fc", 224),
    "resnet50": ArchitectureSpec("resnet50", models.ResNet50_Weights,
                                  models.resnet50, "fc", 224),
    "densenet121": ArchitectureSpec("densenet121", models.DenseNet121_Weights,
                                    models.densenet121, "classifier", 224),
    "convnext_tiny": ArchitectureSpec("convnext_tiny", models.ConvNeXt_Tiny_Weights,
                                      models.convnext_tiny, "classifier.2", 224),
    "shufflenet_v2_x1_0": ArchitectureSpec("shufflenet_v2_x1_0", models.ShuffleNet_V2_X1_0_Weights,
                                           models.shufflenet_v2_x1_0, "fc", 224),
}

DEFAULT_ARCHITECTURE_SWEEP = (
    "mobilenet_v2,mobilenet_v3_large,efficientnet_b0,efficientnet_b2,regnet_x_400mf,resnet50"
)


def supported_architectures() -> tuple[str, ...]:
    return tuple(SPECS)


def get_path_module(model: nn.Module, path: str) -> nn.Module:
    current: nn.Module = model
    for part in path.split("."):
        current = current[int(part)] if part.isdigit() else getattr(current, part)
    return current


def replace_head(model: nn.Module, architecture: str, num_classes: int) -> None:
    head = get_path_module(model, SPECS[architecture].head_path)
    if not isinstance(head, nn.Linear):
        raise TypeError(f"Expected a Linear classifier head for {architecture}, got {type(head).__name__}")
    head_path = SPECS[architecture].head_path
    parent_path = head_path.rsplit(".", 1)[0] if "." in head_path else ""
    parent = get_path_module(model, parent_path) if parent_path else model
    leaf = head_path.split(".")[-1]
    replacement = nn.Linear(head.in_features, num_classes)
    if leaf.isdigit():
        parent[int(leaf)] = replacement
    else:
        setattr(parent, leaf, replacement)


def build_model(architecture: str, num_classes: int, *, pretrained: bool = True) -> tuple[nn.Module, Any]:
    """Create a classifier with the requested number of outputs and return its weights enum value."""
    if architecture not in SPECS:
        raise ValueError(f"Unsupported architecture {architecture!r}; choose from {', '.join(SPECS)}")
    if num_classes < 2:
        raise ValueError("Image classification requires at least two output classes")
    spec = SPECS[architecture]
    weights = spec.weights_enum.DEFAULT if pretrained else None
    model = spec.builder(weights=weights)
    replace_head(model, architecture, num_classes)
    return model, weights


def transform_config(architecture: str, weights=None) -> dict:
    spec = SPECS[architecture]
    if weights is not None:
        preset = weights.transforms()
        crop_size = preset.crop_size
        resize_size = preset.resize_size
        mean = tuple(float(x) for x in preset.mean)
        std = tuple(float(x) for x in preset.std)
        interpolation = str(getattr(preset, "interpolation", "bilinear")).split(".")[-1]
    else:
        crop_size, resize_size = [spec.image_size], [spec.image_size + 32]
        mean, std, interpolation = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), "bilinear"
    return {
        "image_size": int(crop_size[0]),
        "resize_size": int(resize_size[0]),
        "mean": list(mean),
        "std": list(std),
        "interpolation": interpolation,
    }


def make_transforms(architecture: str, weights=None):
    cfg = transform_config(architecture, weights)
    image_size, resize_size = cfg["image_size"], cfg["resize_size"]
    normalize = transforms.Normalize(cfg["mean"], cfg["std"])
    interpolation = {
        "bilinear": transforms.InterpolationMode.BILINEAR,
        "bicubic": transforms.InterpolationMode.BICUBIC,
        "nearest": transforms.InterpolationMode.NEAREST,
        "lanczos": transforms.InterpolationMode.LANCZOS,
    }.get(cfg["interpolation"].lower(), transforms.InterpolationMode.BILINEAR)
    train = transforms.Compose([
        transforms.Resize(resize_size, interpolation=interpolation),
        transforms.RandomResizedCrop((image_size, image_size), scale=(0.72, 1.0), ratio=(0.80, 1.25)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(degrees=12, translate=(0.06, 0.06), scale=(0.92, 1.06)),
        transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 0.6))], p=0.12),
        transforms.ColorJitter(brightness=0.20, contrast=0.18, saturation=0.16, hue=0.025),
        transforms.ToTensor(), normalize,
    ])
    evaluate = transforms.Compose([
        transforms.Resize(resize_size, interpolation=interpolation),
        transforms.CenterCrop((image_size, image_size)),
        transforms.ToTensor(), normalize,
    ])
    return train, evaluate, cfg


def classifier_module(model: nn.Module, architecture: str) -> nn.Module:
    path = SPECS[architecture].head_path
    if "." in path:
        return get_path_module(model, path.rsplit(".", 1)[0])
    return get_path_module(model, path)


def configure_fine_tuning(model: nn.Module, architecture: str, depth: str = "full") -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Train the whole network ("full") or only its last stage plus classifier."""
    for parameter in model.parameters():
        parameter.requires_grad = depth == "full"

    head = classifier_module(model, architecture)
    for parameter in head.parameters():
        parameter.requires_grad = True

    if depth == "full":
        pass
    elif architecture.startswith(("mobilenet", "efficientnet", "densenet", "convnext")):
        backbone = getattr(model, "features", None)
        if backbone is not None and len(backbone) > 0:
            for parameter in backbone[-1].parameters():
                parameter.requires_grad = True
            if len(backbone) > 1 and architecture.startswith(("mobilenet", "efficientnet")):
                for parameter in backbone[-2].parameters():
                    parameter.requires_grad = True
    elif architecture.startswith("resnet"):
        for parameter in model.layer4.parameters():
            parameter.requires_grad = True
    elif architecture.startswith("regnet"):
        trunk = model.trunk_output
        last_stage = list(trunk.children())[-1]
        for parameter in last_stage.parameters():
            parameter.requires_grad = True
    elif architecture.startswith("shufflenet"):
        for module in (model.stage4, model.conv5):
            for parameter in module.parameters():
                parameter.requires_grad = True

    head_ids = {id(p) for p in head.parameters()}
    backbone_parameters = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    head_parameters = [p for p in model.parameters() if p.requires_grad and id(p) in head_ids]
    if not head_parameters:
        raise RuntimeError(f"No trainable classifier parameters found for {architecture}")
    return backbone_parameters, head_parameters


def load_checkpoint_state(model: nn.Module, checkpoint, architecture: str, new_classes: list[str]) -> list[str]:
    """Load same-architecture checkpoint features and copy shared classifier rows by label."""
    import json
    import torch
    from pathlib import Path

    checkpoint = Path(checkpoint)
    sidecar = checkpoint.with_suffix(".classes.json")
    if not sidecar.is_file():
        raise ValueError(f"Checkpoint requires matching metadata sidecar: {sidecar}")
    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    old_classes = metadata.get("classes") if isinstance(metadata, dict) else metadata
    old_arch = metadata.get("architecture", "mobilenet_v2") if isinstance(metadata, dict) else "mobilenet_v2"
    if old_arch != architecture:
        raise ValueError(f"Checkpoint architecture {old_arch!r} does not match requested {architecture!r}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    state = dict(state)
    head_path = SPECS[architecture].head_path
    weight_key = head_path + ".weight"
    bias_key = head_path + ".bias"
    if weight_key not in state or bias_key not in state:
        raise ValueError(f"Checkpoint does not contain classifier tensors {weight_key}/{bias_key}")
    old_weight, old_bias = state.pop(weight_key), state.pop(bias_key)
    missing = model.load_state_dict(state, strict=False)
    if missing.unexpected_keys:
        raise ValueError(f"Checkpoint contains incompatible tensors: {missing.unexpected_keys}")
    allowed_missing = {weight_key, bias_key}
    if set(missing.missing_keys) != allowed_missing:
        raise ValueError(f"Checkpoint backbone mismatch: {missing.missing_keys}")
    head = get_path_module(model, head_path)
    class_to_old = {label: i for i, label in enumerate(old_classes)}
    transferred = []
    import torch.nn as nn
    with torch.no_grad():
        for new_index, label in enumerate(new_classes):
            if label in class_to_old:
                old_index = class_to_old[label]
                head.weight[new_index].copy_(old_weight[old_index])
                head.bias[new_index].copy_(old_bias[old_index])
                transferred.append(label)
    return transferred
