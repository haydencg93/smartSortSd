from collections import Counter
import random

import pytest

from smartsort_ml.split_policy import (
    DISPLAY_MAP,
    REPORTING_LABELS,
    TEST_FRACTION_PER_CLASS,
    TEST_LABELS,
    allocate_splits,
    per_class_test_targets,
)


def make_records(per_class=100, supporting=100, seed=17):
    labels = []
    for label in sorted(TEST_LABELS):
        labels.extend([label] * per_class)
    labels.extend(["rubber"] * supporting)
    random.Random(seed).shuffle(labels)
    records, origins = {}, {}
    for index, label in enumerate(labels):
        digest = f"img-{index:07d}"
        origin = f"photo-{index:07d}"
        records[digest] = {"label": label, "origin": origin}
        origins[origin] = [digest]
    return records, origins


def test_each_evaluated_internal_class_gets_approximately_twenty_percent_test():
    counts = Counter({label: 100 for label in TEST_LABELS})
    assert TEST_FRACTION_PER_CLASS == pytest.approx(0.20)
    assert per_class_test_targets(counts) == {label: 20 for label in sorted(TEST_LABELS)}
    assert "aluminum_can" in TEST_LABELS
    assert "aluminum_can" in REPORTING_LABELS
    assert DISPLAY_MAP["aluminum_can"] == "aluminum_can"
    assert DISPLAY_MAP["battery"] == "electronics"
    assert DISPLAY_MAP["electronics"] == "electronics"
    assert DISPLAY_MAP["trash"] == "trash"
    assert len(REPORTING_LABELS) == 7


def test_split_is_group_safe_and_hits_each_internal_class_target():
    records, origins = make_records(per_class=100, supporting=100)
    classes = sorted({row["label"] for row in records.values()})
    assignment, summary = allocate_splits(records, origins, classes, seed=42)

    assert len(assignment) == len(records)
    assert summary["group_leakage_prevented"] is True
    assert summary["test_target_counts"] == {label: 20 for label in sorted(TEST_LABELS)}
    assert summary["test_actual_counts"] == summary["test_target_counts"]
    assert summary["test_reporting_actual_counts"]["Aluminum Can"] == 20

    for label in TEST_LABELS:
        fractions = summary["per_class_split_counts"][label]["actual_fractions"]
        assert fractions["train"] == pytest.approx(0.60)
        assert fractions["val"] == pytest.approx(0.20)
        assert fractions["test"] == pytest.approx(0.20)

    supporting = summary["per_class_split_counts"]["rubber"]
    assert supporting["test"] == 0
    assert supporting["train"] == 80
    assert supporting["val"] == 20

    by_split_origins = {name: set() for name in ("train", "val", "test")}
    for digest, split in assignment.items():
        by_split_origins[split].add(records[digest]["origin"])
    assert by_split_origins["train"].isdisjoint(by_split_origins["val"])
    assert by_split_origins["train"].isdisjoint(by_split_origins["test"])
    assert by_split_origins["val"].isdisjoint(by_split_origins["test"])


def test_per_category_test_requirement_fails_for_too_small_class():
    counts = Counter({label: 100 for label in TEST_LABELS})
    counts["battery"] = 20
    with pytest.raises(ValueError, match="per-category test split needs more usable images"):
        per_class_test_targets(counts)


def test_grouped_photographs_are_never_partially_assigned():
    records = {}
    origins = {}
    index = 0
    # Two evaluated labels share each original photo; each pair must travel together.
    labels = sorted(TEST_LABELS)
    for pair_index in range(100):
        label_a = labels[pair_index % len(labels)]
        label_b = labels[(pair_index + 1) % len(labels)]
        origin = f"shared-photo-{pair_index:04d}"
        group = []
        for label in (label_a, label_b):
            digest = f"img-{index:07d}"
            index += 1
            records[digest] = {"label": label, "origin": origin}
            group.append(digest)
        origins[origin] = group

    # Keep the fixture sufficiently large and balanced by adding independent examples.
    for label in labels:
        for _ in range(100):
            origin = f"independent-{label}-{_}"
            digest = f"img-{index:07d}"
            index += 1
            records[digest] = {"label": label, "origin": origin}
            origins[origin] = [digest]

    assignment, summary = allocate_splits(records, origins, labels, seed=7)
    for origin, digests in origins.items():
        observed = {assignment[digest] for digest in digests}
        assert len(observed) == 1
