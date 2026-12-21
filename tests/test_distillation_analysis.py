"""Tests for station 2: run classification, paired statistics, per-image analysis, distillation loss."""

import math

import pytest

from animal_vit.distillation_analysis import (
    compare_independent,
    confusion_rows,
    errors_inside_outside,
    repeated_teacher_errors,
    student_of,
    teacher_family,
    teacher_group,
    teacher_reference,
    teacher_seed,
)
from animal_vit.report_tools import paired_stats


# ------------------------------------------------------------------ paired statistics
def test_paired_stats_pairs_by_seed_and_applies_two_se_rule():
    base = {1: 90.0, 2: 91.0, 3: 89.0}
    other = {1: 90.5, 2: 91.6, 3: 89.4, 4: 99.0}  # seed 4 has no partner and is ignored
    r = paired_stats(base, other)
    assert r["n"] == 3
    assert r["mean"] == pytest.approx(0.5)
    assert r["std"] == pytest.approx(0.1)
    assert r["significant"]  # 0.5 > 2 * 0.1 / sqrt(3)


def test_paired_stats_noisy_gain_is_not_significant():
    assert not paired_stats({1: 0.0, 2: 0.0, 3: 0.0}, {1: 2.0, 2: -1.0, 3: 0.5})["significant"]


def test_paired_stats_one_seed_has_unknown_spread():
    r = paired_stats({1: 0.0}, {1: 1.0})
    assert r["n"] == 1 and math.isnan(r["se"]) and not r["significant"]


def test_paired_stats_without_common_seeds_is_none():
    assert paired_stats({1: 1.0}, {2: 1.0}) is None


def test_compare_independent():
    big = {"mean": 0.02, "se": 0.002, "n": 3}
    small = {"mean": 0.005, "se": 0.002, "n": 3}
    assert compare_independent(big, small) == "ja"
    assert compare_independent(small, big) == "nein, umgekehrt"
    noisy = {"mean": 0.006, "se": 0.01, "n": 3}
    assert compare_independent(noisy, small).startswith("nicht unterscheidbar")
    assert "unbekannt" in compare_independent({"mean": 0.01, "se": math.nan, "n": 1}, small)


# ------------------------------------------------------------------ run classification
def test_student_and_teacher_classification():
    assert student_of("facebook/deit-tiny-patch16-224") == "DeiT-Ti"
    assert student_of("facebook/deit-small-patch16-224") == "DeiT-S"
    assert teacher_family(None) == "none"
    assert teacher_family("runs/ms1_vit_b16_lora_r4_s2") == "ViT"
    assert teacher_family("runs/ms1_convnext_t_s1") == "CNN"
    assert teacher_family("runs/ms1_vit_b16_lora_r4_s2/model") == "ViT"  # model/ subfolder is allowed
    assert teacher_seed("runs/ms1_vit_b16_lora_r4_s2/model") == 2
    assert teacher_group("runs/ms1_vit_b16_lora_r4_s2") == "ms1_vit_b16_lora_r4"


# ------------------------------------------------------------------ per-image analysis
def test_repeated_teacher_errors_counts_only_teacher_errors_with_same_class():
    true = ["a", "a", "b", "b"]
    teacher = ["b", "a", "a", "c"]  # wrong on images 0, 2, 3
    student = ["b", "b", "b", "c"]  # repeats 0 and 3, not 2
    assert repeated_teacher_errors(true, teacher, student) == pytest.approx(2 / 3)


def test_repeated_teacher_errors_checks_that_images_match():
    with pytest.raises(ValueError):
        repeated_teacher_errors(["a", "b"], ["a", "a"], ["a", "b"], teacher_true=["b", "a"])


def test_repeated_teacher_errors_is_nan_without_teacher_errors():
    assert math.isnan(repeated_teacher_errors(["a"], ["a"], ["b"]))


def test_errors_inside_outside_splits_by_true_class():
    true = ["pit", "pit", "beagle", "boxer"]
    pred = ["staff", "pit", "basset", "boxer"]
    assert errors_inside_outside(true, pred, ["pit", "staff", "boxer"]) == (1, 1)


def test_confusion_rows_pool_other_classes_and_normalise():
    true = ["pit", "pit", "pit", "pit", "staff"]
    pred = ["pit", "staff", "staff", "beagle", "staff"]
    rows = confusion_rows(true, pred, ["pit", "staff", "boxer"])
    assert rows["pit"] == {"pit": 0.25, "staff": 0.5, "boxer": 0.0, "andere": 0.25}
    assert rows["staff"]["staff"] == 1.0
    assert set(rows["boxer"].values()) == {0.0}  # class without images


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        errors_inside_outside(["a"], ["a", "b"], ["a"])


# ------------------------------------------------------------------ loss and config
def test_distillation_loss():
    torch = pytest.importorskip("torch")
    from animal_vit.training import distillation_loss

    ce = torch.tensor(1.3)
    logits = torch.tensor([[2.0, 0.5, -1.0], [0.1, 0.2, 0.3]])
    # alpha = 1 is plain cross entropy; identical logits give KL = 0
    assert distillation_loss(ce, logits, logits * 0 + 5, 1.0, 4.0).item() == pytest.approx(1.3)
    assert distillation_loss(ce, logits, logits, 0.5, 4.0).item() == pytest.approx(0.65)
    # the soft term is positive for different distributions and scaled by T^2
    other = torch.tensor([[0.0, 2.0, 0.0], [1.0, 0.0, 0.0]])
    soft = distillation_loss(torch.tensor(0.0), logits, other, 0.0, 1.0).item()
    assert soft > 0
    kl_t2 = distillation_loss(torch.tensor(0.0), logits, other, 0.0, 2.0).item()
    assert kl_t2 > 0


def test_distillation_config_rejects_bad_values():
    from animal_vit.config import DistillationConfig

    with pytest.raises(ValueError):
        DistillationConfig(alpha=1.5)
    with pytest.raises(ValueError):
        DistillationConfig(temperature=0)


def test_teacher_reference_is_relative_to_the_vit_teacher():
    assert teacher_reference(0.96, 86.0, 0.96, 86.0) == (1.0, 1.0)
    relative, compression = teacher_reference(0.9478, 27.8, 0.9611, 85.9)
    assert relative == pytest.approx(0.9862, abs=1e-4)
    assert compression == pytest.approx(3.09, abs=0.01)
