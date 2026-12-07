"""Source-photo-safe train/validation/test allocation for Smart Sort.

Each of the eight evaluated internal categories receives its own approximately
20% test sample. This is a per-category proportion, not 20% of the entire
combined dataset. The seven partner-facing categories aggregate related model
outputs for reporting. Supporting material classes remain in train/validation.
"""
from __future__ import annotations

import math
import random
from collections import Counter
from typing import Mapping

TEST_FRACTION_PER_CLASS = 0.20
TEST_LABELS = frozenset({
    "aluminum_can", "battery", "cardboard", "electronics", "glass", "paper",
    "plastic_container", "trash",
})
REPORTING_LABELS = (
    "cardboard", "electronics", "glass", "paper", "trash", "plastic_container",
    "aluminum_can",
)
DISPLAY_MAP = {
    "aluminum_can": "aluminum_can",
    "battery": "electronics",
    "electronics": "electronics",
    "cardboard": "cardboard",
    "glass": "glass",
    "paper": "paper",
    "plastic_container": "plastic_container",
    "trash": "trash",
}


def per_class_test_targets(class_counts: Mapping[str, int], *, min_test_per_class: int = 5) -> dict[str, int]:
    """Request 20% of each evaluated class, rounded to a whole image.

    Classes must retain at least two examples outside testing. Dataset setup
    applies its own higher minimum-image/origin requirements before this point.
    """
    missing = sorted(label for label in TEST_LABELS if int(class_counts.get(label, 0)) <= 0)
    if missing:
        raise ValueError(f"Required evaluated classes have no usable images: {missing}")
    targets = {
        label: int(math.floor(int(class_counts[label]) * TEST_FRACTION_PER_CLASS + 0.5))
        for label in sorted(TEST_LABELS)
    }
    too_small = {
        label: {"available": int(class_counts[label]), "required_test": int(target)}
        for label, target in targets.items()
        if target < min_test_per_class or int(class_counts[label]) < target + 2
    }
    if too_small:
        raise ValueError(
            "The per-category test split needs more usable images in these classes "
            f"(at least {min_test_per_class} test images and two remaining images): {too_small}."
        )
    return targets


def select_origin_groups(
    group_counts: Mapping[str, Counter],
    targets: Mapping[str, int],
    *,
    seed: int,
    allowed_labels: set[str] | frozenset[str] | None = None,
    tolerance_fraction: float = 0.05,
    min_tolerance: int = 1,
) -> tuple[set[str], Counter]:
    """Select whole original-photo groups close to each class quota.

    All crops associated with one original photograph move together. Groups
    containing a class outside ``allowed_labels`` are skipped for that split,
    rather than leaking part of a multi-object photograph across partitions.
    """
    rng = random.Random(seed)
    target_labels = set(targets)
    eligible: dict[str, Counter] = {}
    by_label: dict[str, list[str]] = {label: [] for label in targets}
    tie_break: dict[str, float] = {}

    for origin, counts in group_counts.items():
        if not counts:
            continue
        labels = set(counts)
        if not labels.issubset(target_labels):
            continue
        if allowed_labels is not None and not labels.issubset(allowed_labels):
            continue
        eligible[origin] = counts
        tie_break[origin] = rng.random()
        for label in labels:
            by_label[label].append(origin)

    for label in by_label:
        by_label[label].sort(
            key=lambda origin: (sum(eligible[origin].values()), tie_break[origin])
        )

    tolerances = {
        label: max(min_tolerance, math.ceil(int(target) * tolerance_fraction))
        for label, target in targets.items()
    }
    upper_bounds = {
        label: int(target) + tolerances[label]
        for label, target in targets.items()
    }
    cursors = {label: 0 for label in targets}
    selected: set[str] = set()
    selected_counts: Counter = Counter()

    while True:
        outstanding = [
            label for label, target in targets.items()
            if selected_counts[label] < int(target)
        ]
        if not outstanding:
            break
        outstanding.sort(
            key=lambda label: (
                (int(targets[label]) - selected_counts[label]) / max(int(targets[label]), 1),
                -len(by_label[label]),
            ),
            reverse=True,
        )
        chosen = None
        for label in outstanding:
            candidates = by_label[label]
            cursor = cursors[label]
            while cursor < len(candidates):
                origin = candidates[cursor]
                cursor += 1
                cursors[label] = cursor
                if origin in selected:
                    continue
                counts = eligible[origin]
                if any(
                    selected_counts[other] + count > upper_bounds[other]
                    for other, count in counts.items()
                ):
                    continue
                chosen = origin
                break
            if chosen is not None:
                break
        if chosen is None:
            break
        selected.add(chosen)
        selected_counts.update(eligible[chosen])

    missed = {}
    for label, target in targets.items():
        tolerance = tolerances[label]
        if abs(selected_counts[label] - int(target)) > tolerance:
            missed[label] = {
                "target": int(target),
                "actual": int(selected_counts[label]),
                "tolerance": int(tolerance),
            }
    if missed:
        raise ValueError(
            "Could not meet per-category test targets while keeping every crop from "
            "an original photograph together. Per-class discrepancies: "
            f"{missed}. Add independent photographs or review source grouping; "
            "no source data has been moved or deleted."
        )
    return selected, selected_counts


def allocate_splits(
    records: Mapping[str, dict],
    origin_records: Mapping[str, list[str]],
    classes: list[str] | tuple[str, ...],
    *,
    seed: int = 42,
    min_test_per_class: int = 5,
) -> tuple[dict[str, str], dict]:
    """Assign test ≈20% of each evaluated class; validation ≈20% of each class.

    The remaining supporting classes are split 80/20 between training and
    validation and are not part of the focused partner-facing test report.
    """
    total = len(records)
    if total == 0:
        raise ValueError("Cannot split an empty dataset")
    classes = list(classes)
    class_counts = Counter(rec["label"] for rec in records.values())
    test_targets = per_class_test_targets(class_counts, min_test_per_class=min_test_per_class)

    groups = {
        origin: Counter(records[digest]["label"] for digest in digests if digest in records)
        for origin, digests in origin_records.items()
    }
    groups = {origin: counts for origin, counts in groups.items() if counts}

    test_origins, test_counts = select_origin_groups(
        groups,
        test_targets,
        seed=seed,
        allowed_labels=TEST_LABELS,
        tolerance_fraction=0.05,
        min_tolerance=1,
    )

    remaining_groups = {
        origin: counts for origin, counts in groups.items() if origin not in test_origins
    }
    remaining_counts: Counter = Counter()
    for counts in remaining_groups.values():
        remaining_counts.update(counts)

    # For classes with a test sample, reserve 25% of the remaining 80% for
    # validation (=20% of the original class). Supporting classes have no test
    # sample, so reserve 20% for validation and retain 80% for training.
    val_targets = {}
    for label in classes:
        available = int(remaining_counts[label])
        if available <= 0:
            continue
        fraction_of_remaining = 0.25 if label in TEST_LABELS else 0.20
        val_targets[label] = max(1, int(math.floor(available * fraction_of_remaining + 0.5)))

    val_origins, val_counts = select_origin_groups(
        remaining_groups,
        val_targets,
        seed=seed + 1,
        allowed_labels=set(classes),
        tolerance_fraction=0.05,
        min_tolerance=1,
    )

    assignment: dict[str, str] = {}
    for origin, digests in origin_records.items():
        split = "test" if origin in test_origins else "val" if origin in val_origins else "train"
        for digest in digests:
            if digest in records:
                assignment[digest] = split

    actual_counts = {split: Counter() for split in ("train", "val", "test")}
    split_origins = {split: set() for split in ("train", "val", "test")}
    for digest, split in assignment.items():
        rec = records[digest]
        actual_counts[split][rec["label"]] += 1
        split_origins[split].add(rec["origin"])

    if len(assignment) != total:
        raise RuntimeError(f"Split assignment lost images ({len(assignment)} != {total})")
    if (
        split_origins["train"] & split_origins["val"]
        or split_origins["train"] & split_origins["test"]
        or split_origins["val"] & split_origins["test"]
    ):
        raise RuntimeError("Original-photo leakage detected between data splits")

    empty_training = [label for label in classes if actual_counts["train"][label] < 1]
    empty_validation = [label for label in classes if actual_counts["val"][label] < 1]
    if empty_training or empty_validation:
        raise ValueError(
            f"Some retained classes lack training/validation examples: "
            f"train={empty_training}, validation={empty_validation}"
        )

    per_class_counts = {}
    for label in classes:
        available = int(class_counts[label])
        per_class_counts[label] = {
            split: int(actual_counts[split][label]) for split in ("train", "val", "test")
        }
        per_class_counts[label]["total"] = available
        per_class_counts[label]["actual_fractions"] = {
            split: (actual_counts[split][label] / available if available else 0.0)
            for split in ("train", "val", "test")
        }

    reporting_test_counts = {
        "Cardboard": int(test_counts["cardboard"]),
        "Electronics": int(test_counts["electronics"] + test_counts["battery"]),
        "Glass": int(test_counts["glass"]),
        "Paper": int(test_counts["paper"]),
        "Trash": int(test_counts["trash"]),
        "Plastic Container": int(test_counts["plastic_container"]),
        "Aluminum Can": int(test_counts["aluminum_can"]),
    }
    summary = {
        "split_policy": "per-evaluated-class 60/20/20; supporting classes 80/20 train/validation",
        "requested_per_class_fractions": {
            "evaluated_classes": {"train": 0.60, "val": 0.20, "test": 0.20},
            "supporting_classes": {"train": 0.80, "val": 0.20, "test": 0.00},
        },
        "actual_split_fractions": {
            split: actual_counts[split].total() / total for split in actual_counts
        },
        "test_target_counts": {key: int(value) for key, value in test_targets.items()},
        "test_actual_counts": {key: int(test_counts[key]) for key in test_targets},
        "split_counts": {
            split: {key: int(value) for key, value in actual_counts[split].items()}
            for split in actual_counts
        },
        "per_class_split_counts": per_class_counts,
        "test_reporting_categories": list(REPORTING_LABELS),
        "test_reporting_actual_counts": reporting_test_counts,
        "test_fraction_per_evaluated_class": TEST_FRACTION_PER_CLASS,
        "test_unallocated_supporting_classes": sorted(set(classes) - TEST_LABELS),
        "group_leakage_prevented": True,
        "origin_group_counts": {split: len(split_origins[split]) for split in split_origins},
    }
    return assignment, summary
