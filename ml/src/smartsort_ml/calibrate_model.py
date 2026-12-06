"""Fit checkpoint temperature from a class-matched labeled validation folder.

Run from the repository root:
python -m smartsort_ml.calibrate_model --checkpoint artifacts/models/smart_sort_classifier/smart_sort_classifier.pth `
    --validation-dir PATH_TO_MATCHING_VALIDATION_SPLIT
"""
import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from .app import build_preprocess
from .model_utils import build_model, fit_temperature


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--validation-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    checkpoint = args.checkpoint.resolve()
    metadata_path = checkpoint.with_suffix(".classes.json")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Checkpoint metadata not found: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or not isinstance(metadata.get("classes"), list):
        raise ValueError(f"Expected class metadata in {metadata_path}")
    classes = metadata["classes"]
    dataset = ImageFolder(args.validation_dir, transform=build_preprocess(metadata))
    missing_or_extra = set(classes).symmetric_difference(dataset.classes)
    if missing_or_extra:
        raise ValueError(
            "Validation folders must match checkpoint classes exactly; "
            f"differing labels: {sorted(missing_or_extra)}"
        )

    model, _weights = build_model(metadata["architecture"], len(classes), pretrained=False)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state, strict=True)
    model.to(args.device).eval()
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    class_indices = {name: index for index, name in enumerate(classes)}
    target_remap = torch.tensor([class_indices[name] for name in dataset.classes])
    all_logits = []
    all_targets = []
    with torch.inference_mode():
        for images, folder_targets in loader:
            all_logits.append(model(images.to(args.device)).cpu())
            all_targets.append(target_remap[folder_targets])
    logits = torch.cat(all_logits)
    targets = torch.cat(all_targets)
    temperature = fit_temperature(logits, targets)
    before = torch.nn.functional.cross_entropy(logits, targets).item()
    after = torch.nn.functional.cross_entropy(logits / temperature, targets).item()
    if not math.isfinite(after) or after > before + 1e-8:
        raise RuntimeError(
            f"Temperature fitting did not improve validation NLL ({before:.6f} -> {after:.6f})"
        )
    metadata["temperature"] = temperature
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(
        f"Fitted temperature={temperature:.6f} on {len(dataset)} validation images; "
        f"NLL {before:.6f} -> {after:.6f}. Updated {metadata_path}"
    )


if __name__ == "__main__":
    main()
