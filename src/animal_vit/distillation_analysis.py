"""What does a distilled student take over from its teacher? (station 2, per-image analysis).

All functions work on plain sequences of class names (``true``, ``predicted``) as written by
``predictions.csv`` of every run, so they need neither PyTorch nor the images. They are used by
``scripts/report_ms2.py`` (numbers in ``results/ms2/REPORT.md``) and ``scripts/paper_figures_ms2.py``.

- :func:`paired_differences` - per-seed differences of a metric, with mean, std and the 2-SE criterion
- :func:`repeated_teacher_errors` - share of the teacher's errors that the student repeats exactly
- :func:`errors_inside_outside` - errors on a group of classes (e.g. the bully breeds) and on the rest
- :func:`confusion_rows` - row-normalised confusion counts restricted to a group of classes
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

#: The four similar "bully" breeds that cause most errors in stations 1 and 2.
BULLY_BREEDS = ("American Pit Bull Terrier", "Staffordshire Bull Terrier", "American Bulldog", "Boxer")


def paired_differences(base: Mapping[int, float], other: Mapping[int, float]) -> dict[str, float]:
    """Differences ``other[seed] - base[seed]`` over the seeds both contain.

    Returns ``mean``, ``std`` (sample standard deviation, 0 for one seed), ``n`` and ``robust``:
    1.0 if ``|mean|`` is larger than two standard errors of the differences, else 0.0 (the
    criterion of the station-2 paper; with three seeds a rough rule, not a test).
    """
    seeds = sorted(set(base) & set(other))
    if not seeds:
        raise ValueError("no common seeds")
    diffs = [other[s] - base[s] for s in seeds]
    n = len(diffs)
    mean = sum(diffs) / n
    std = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1)) if n > 1 else 0.0
    se = std / math.sqrt(n) if n > 1 else math.inf
    return {"mean": mean, "std": std, "n": float(n), "robust": float(abs(mean) > 2 * se)}


def repeated_teacher_errors(true: Sequence[str], teacher: Sequence[str], student: Sequence[str]) -> float:
    """Share of the teacher's wrong predictions that the student repeats with the same wrong class.

    Only images the teacher gets wrong count; ``nan`` if the teacher makes no error.
    """
    _check_lengths(true, teacher, student)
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


def _check_lengths(*seqs: Sequence) -> None:
    """Raise if the sequences (one entry per test image) differ in length."""
    if len({len(s) for s in seqs}) > 1:
        raise ValueError("all sequences need one entry per test image")
