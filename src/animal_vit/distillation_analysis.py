"""Station 2 (distillation): classify runs and analyse what a student takes over from its teacher.

All per-image functions work on plain sequences of class names (``true``, ``predicted``) as written by
``predictions.csv`` of every run, so they need neither PyTorch nor the images. They are used by
``scripts/report_ms2.py`` (numbers in ``results/ms2/REPORT.md``) and ``scripts/paper_figures_ms2.py``.
Paired comparisons over seeds use :func:`animal_vit.report_tools.paired_stats`.

- :func:`student_of`, :func:`teacher_family`, :func:`teacher_seed` - classify a run from its config
- :func:`compare_independent` - is one gain larger than another (two independent paired gains)?
- :func:`repeated_teacher_errors` - share of the teacher's errors that the student repeats exactly
- :func:`errors_inside_outside` - errors on a group of classes (e.g. the bully breeds) and on the rest
- :func:`confusion_rows` - row-normalised confusion counts restricted to a group of classes
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

from animal_vit.report_tools import group_of, seed_of

#: The four similar "bully" breeds that cause most errors in stations 1 and 2.
BULLY_BREEDS = ("American Pit Bull Terrier", "Staffordshire Bull Terrier", "American Bulldog", "Boxer")
#: Hugging Face checkpoint fragment -> student name.
STUDENTS = {"deit-tiny": "DeiT-Ti", "deit-small": "DeiT-S"}


def student_of(checkpoint: str | None) -> str:
    """Short student name of a checkpoint (``facebook/deit-tiny-patch16-224`` -> ``DeiT-Ti``)."""
    return next((v for k, v in STUDENTS.items() if k in (checkpoint or "")), checkpoint or "?")


def _teacher_dir(teacher: str) -> Path:
    """Run directory of a teacher path; ``distillation.teacher`` may also point at its ``model/`` subfolder."""
    path = Path(teacher)
    return path.parent if path.name == "model" else path


def teacher_family(teacher: str | None) -> str:
    """``"none"`` without teacher, else ``"ViT"`` or ``"CNN"`` from the teacher run's name (``"other"`` if unknown)."""
    if not teacher:
        return "none"
    name = _teacher_dir(teacher).name
    if "ms1_vit" in name:
        return "ViT"
    return "CNN" if any(c in name for c in ("resnet", "convnext")) else "other"


def teacher_seed(teacher: str | None) -> int | None:
    """Seed of the teacher run (``runs/ms1_vit_b16_lora_r4_s2`` -> 2), ``None`` without teacher."""
    return seed_of(_teacher_dir(teacher).name) if teacher else None


def teacher_group(teacher: str | None) -> str | None:
    """Group (run name without seed) of the teacher run, ``None`` without teacher."""
    return group_of(_teacher_dir(teacher).name) if teacher else None


def compare_independent(a: Mapping, b: Mapping) -> str:
    """Is gain ``a`` larger than gain ``b``? Both are results of ``paired_stats``.

    Assumes the two gains are **independent** (no shared runs), so their standard errors add in
    quadrature. Gains that share runs, such as two teachers distilling into the same student, must be
    compared directly with ``paired_stats`` on the two conditions instead. Returns ``"ja"``,
    ``"nein, umgekehrt"`` or ``"nicht unterscheidbar (...)"`` (gap within two combined standard errors).
    """
    gap = a["mean"] - b["mean"]
    ses = [x.get("se", math.nan) for x in (a, b)]
    if min(a["n"], b["n"]) < 2 or any(math.isnan(s) for s in ses):
        return ("ja" if gap > 0 else "nein") + " (Streuung unbekannt)"
    se = math.sqrt(sum(s**2 for s in ses))
    if se == 0 or abs(gap) <= 2 * se:
        return f"nicht unterscheidbar (Differenz {100 * gap:+.2f} pp, im Rauschen)"
    return "ja" if gap > 0 else "nein, umgekehrt"


def repeated_teacher_errors(
    true: Sequence[str],
    teacher: Sequence[str],
    student: Sequence[str],
    teacher_true: Sequence[str] | None = None,
) -> float:
    """Share of the teacher's wrong predictions that the student repeats with the same wrong class.

    ``true`` are the labels of the student's predictions; pass the teacher's own labels as
    ``teacher_true`` to check that both refer to the same images in the same order. Only images the
    teacher gets wrong count; ``nan`` if the teacher makes no error.
    """
    _check_lengths(true, teacher, student)
    if teacher_true is not None and list(teacher_true) != list(true):
        raise ValueError("teacher and student predictions do not refer to the same test images")
    wrong = [i for i, (y, t) in enumerate(zip(true, teacher)) if t != y]
    if not wrong:
        return math.nan
    return sum(student[i] == teacher[i] for i in wrong) / len(wrong)


def errors_inside_outside(true: Sequence[str], predicted: Sequence[str], group: Sequence[str]) -> tuple[int, int]:
    """Number of errors on images whose true class is in ``group`` and on all other images."""
    _check_lengths(true, predicted)
    members = set(group)
    inside = sum(1 for y, p in zip(true, predicted) if p != y and y in members)
    outside = sum(1 for y, p in zip(true, predicted) if p != y and y not in members)
    return inside, outside


def confusion_rows(
    true: Sequence[str], predicted: Sequence[str], group: Sequence[str], other: str = "andere"
) -> dict[str, dict[str, float]]:
    """Row-normalised confusions for the classes in ``group``.

    ``result[a][b]`` is the share of images of class ``a`` predicted as ``b``; predictions outside
    ``group`` are pooled under ``other``. Rows of classes without images are all zero.
    """
    _check_lengths(true, predicted)
    columns = [*group, other]
    rows: dict[str, dict[str, float]] = {}
    for a in group:
        preds = [p for y, p in zip(true, predicted) if y == a]
        counts = dict.fromkeys(columns, 0.0)
        for p in preds:
            counts[p if p in group else other] += 1
        rows[a] = {c: (v / len(preds) if preds else 0.0) for c, v in counts.items()}
    return rows


def teacher_reference(accuracy: float, params: float, vit_accuracy: float, vit_params: float) -> tuple[float, float]:
    """Accuracy relative to the ViT teacher and compression against it, for a row of the main table.

    The same two columns the students get, so that teacher rows (the references) stay comparable:
    the ViT teacher itself is ``(1.0, 1.0)``, the CNN teacher e.g. ``(0.986, 3.1)``.
    """
    return accuracy / vit_accuracy, vit_params / params


def _check_lengths(*seqs: Sequence) -> None:
    """Raise if the sequences (one entry per test image) differ in length."""
    if len({len(s) for s in seqs}) > 1:
        raise ValueError("all sequences need one entry per test image")
