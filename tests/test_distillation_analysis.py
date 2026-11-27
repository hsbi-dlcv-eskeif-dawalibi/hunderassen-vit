"""Tests for the per-image analysis of station 2 (animal_vit.distillation_analysis)."""

import math

import pytest

from animal_vit.distillation_analysis import (
    confusion_rows,
    errors_inside_outside,
    paired_differences,
    repeated_teacher_errors,
)


def test_paired_differences_pairs_by_seed_and_applies_two_se_rule():
    base = {1: 90.0, 2: 91.0, 3: 89.0}
    other = {1: 90.5, 2: 91.6, 3: 89.4, 4: 99.0}  # seed 4 has no partner and is ignored
    r = paired_differences(base, other)
    assert r["n"] == 3
    assert r["mean"] == pytest.approx(0.5)
    assert r["std"] == pytest.approx(0.1)
    assert r["robust"] == 1.0  # 0.5 > 2 * 0.1 / sqrt(3)


def test_paired_differences_noisy_gain_is_not_robust():
    r = paired_differences({1: 0.0, 2: 0.0, 3: 0.0}, {1: 2.0, 2: -1.0, 3: 0.5})
    assert r["robust"] == 0.0


def test_paired_differences_needs_common_seeds():
    with pytest.raises(ValueError):
        paired_differences({1: 1.0}, {2: 1.0})


def test_repeated_teacher_errors_counts_only_teacher_errors_with_same_class():
    true = ["a", "a", "b", "b"]
    teacher = ["b", "a", "a", "c"]  # wrong on images 0, 2, 3
    student = ["b", "b", "b", "c"]  # repeats 0 and 3, not 2
    assert repeated_teacher_errors(true, teacher, student) == pytest.approx(2 / 3)


def test_repeated_teacher_errors_is_nan_without_teacher_errors():
    assert math.isnan(repeated_teacher_errors(["a"], ["a"], ["b"]))


def test_errors_inside_outside_splits_by_true_class():
    true = ["pit", "pit", "beagle", "boxer"]
    pred = ["staff", "pit", "basset", "boxer"]
    assert errors_inside_outside(true, pred, ["pit", "staff", "boxer"]) == (1, 1)


def test_confusion_rows_pool_other_classes_and_normalise():
    true = ["pit", "pit", "pit", "pit", "staff"]
    pred = ["pit", "staff", "staff", "beagle", "staff"]
    rows = confusion_rows(true, pred, ["pit", "staff"])
    assert rows["pit"] == {"pit": 0.25, "staff": 0.5, "andere": 0.25}
    assert rows["staff"]["staff"] == 1.0


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        errors_inside_outside(["a"], ["a", "b"], ["a"])
