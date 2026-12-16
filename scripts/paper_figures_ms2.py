"""German, column-sized figures for the station-2 paper (``paper/ms2``).

``scripts/report_ms2.py`` writes English overview figures into ``results/ms2``. This script redraws the
figures that appear in the paper from the same files, with German labels and sizes that match the column
width of the CVPR template (8.4 cm), like ``scripts/paper_figures.py`` does for station 1.

Style: one colour per condition, fixed in every figure (without distillation, ViT teacher, CNN teacher;
a colour-blind-safe palette, checked for colour-vision deficiencies), a second encoding through the
marker shape, no top and right frame, light grid, light-to-dark single-hue colour map for magnitudes.

Inputs (produced by ``make station2`` and ``make report-ms1``): ``results/ms2/runs.csv``,
``results/ms1/methods.csv``, ``results/ms1/best_models.json`` (always read from ``results/``) and the run
folders under ``--runs`` (``classification_report.csv``, ``history.json``, ``predictions.csv``). The
confusion figure also shows test images, so it needs the dataset (``make data``). Run groups follow the
names of ``make station2``. Output: ``results/paper/ms2/``.

    python scripts/paper_figures_ms2.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401

from animal_vit.distillation_analysis import BULLY_BREEDS, confusion_rows
from animal_vit.paper_style import COLUMN
from animal_vit.paper_style import apply_paper_style as _style
from animal_vit.paper_style import comma_axis as _comma
from animal_vit.paths import RESULTS_DIR, RUNS_DIR
from animal_vit.report_tools import group_of, paired_stats, per_breed_f1

#: Main conditions of station 2: (student, teacher family or "none") -> run group.
GROUPS = {
    ("DeiT-Ti", "none"): "ms2_deit_tiny",
    ("DeiT-Ti", "ViT"): "ms2_deit_tiny_distilled",
    ("DeiT-Ti", "CNN"): "ms2_deit_tiny_cnnkd",
    ("DeiT-S", "none"): "ms2_deit_small",
    ("DeiT-S", "ViT"): "ms2_deit_small_distilled",
    ("DeiT-S", "CNN"): "ms2_deit_small_cnnkd",
}
INK, INK_2, MUTED, GRID = "#0b0b0b", "#52514e", "#8c8b87", "#e4e3df"
#: Marker, colour and label per teacher condition (same in every figure).
TEACHER_STYLE = {
    "none": ("o", "#2a78d6", "ohne Distillation"),
    "ViT": ("s", "#eb6834", "mit ViT-Teacher"),
    "CNN": ("^", "#1baf7a", "mit CNN-Teacher"),
}
TEACHER_MODEL = "#3d3c39"  # the teachers themselves: neutral, so the students stand out


def _look() -> None:
    """Shared look on top of the station-1 font sizes: no top/right frame, light grid, grey axes."""
    import matplotlib

    _style()
    matplotlib.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": INK_2,
            "axes.labelcolor": INK,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.5,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "savefig.facecolor": "white",
        }
    )


def _runs(path: Path):
    import pandas as pd

    return pd.read_csv(path)


def _save(fig, out: Path) -> None:
    import matplotlib.pyplot as plt

    fig.savefig(out, dpi=400)
    plt.close(fig)


def _paired_gain(df, student: str, teacher: str) -> tuple[float, float]:
    """Mean and std of (with KD - without KD) test accuracy in pp, paired by seed (``paired_stats``)."""
    base = df[df.group == GROUPS[(student, "none")]].set_index("seed").accuracy.to_dict()
    kd = df[df.group == GROUPS[(student, teacher)]].set_index("seed").accuracy.to_dict()
    d = paired_stats(base, kd)
    if d is None:
        raise ValueError(f"no common seeds for {student} with/without {teacher} teacher")
    return 100 * d["mean"], 100 * d["std"]


def size(runs_csv: Path, methods_csv: Path, best_json: Path, out: Path) -> None:
    """Test accuracy over parameters: students with/without KD, both teachers, station-1 methods in grey."""
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter

    df = _runs(runs_csv)
    s1 = pd.read_csv(methods_csv).set_index("group")
    best = json.loads(best_json.read_text())
    fig, ax = plt.subplots(figsize=(COLUMN, 2.6))
    teachers = [best[f]["group"] for f in ("vit", "cnn")]
    others = s1.drop(index=[g for g in teachers if g in s1.index])
    ax.scatter(others.total_params_mean / 1e6, 100 * others.accuracy_mean, s=12, color="#cfcec9", zorder=1,
               linewidths=0)  # fmt: skip
    for fam, marker, name in (("vit", "*", "ViT-Teacher"), ("cnn", "P", "CNN-Teacher")):
        r = s1.loc[best[fam]["group"]]
        x, y, e = r.total_params_mean / 1e6, 100 * r.accuracy_mean, 100 * r.accuracy_std
        ax.vlines(x, y - e, y + e, color=TEACHER_MODEL, lw=0.8, zorder=3)
        ax.scatter(x, y, marker=marker, s=46 if marker == "*" else 26, color=TEACHER_MODEL, zorder=4,
                   edgecolors="white", linewidths=0.6)  # fmt: skip
        ax.annotate(name, (x, y + e), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                    fontsize=6.3, color=INK)  # fmt: skip
    offset = {"none": 0.9, "ViT": 1.0, "CNN": 1.11}
    for student in ("DeiT-Ti", "DeiT-S"):
        points = {}
        for teacher in ("none", "ViT", "CNN"):
            part = df[df.group == GROUPS[(student, teacher)]]
            marker, color, _ = TEACHER_STYLE[teacher]
            x = part.total_params.mean() / 1e6 * offset[teacher]
            y, e = 100 * part.accuracy.mean(), 100 * part.accuracy.std()
            points[teacher] = (x, y, e)
            ax.vlines(x, y - e, y + e, color=color, lw=0.8, zorder=3)
            ax.scatter(x, y, marker=marker, s=20, color=color, zorder=4, edgecolors="white", linewidths=0.6)
        (x0, y0, _), (x1, y1, _) = points["none"], points["ViT"]
        ax.annotate("", (x1, y1), (x0, y0), zorder=2,
                    arrowprops={"arrowstyle": "-|>", "color": MUTED, "lw": 0.6, "mutation_scale": 6,
                                "shrinkA": 3, "shrinkB": 3})  # fmt: skip
        low = min(y - e for _, y, e in points.values())
        ax.annotate(student, (points["ViT"][0], low), xytext=(0, -4), textcoords="offset points", ha="center",
                    va="top", fontsize=6.5, color=INK, fontweight="bold")  # fmt: skip
    ax.set_xscale("log")
    ax.set_xlim(3.5, 140)
    ax.set_ylim(88.2, 97.4)
    ax.xaxis.set_major_locator(FixedLocator([5, 10, 20, 50, 100]))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(axis="x", visible=False)
    ax.set(xlabel="Parameter in Millionen (logarithmische Skala)", ylabel="Test-Accuracy (%)")
    _comma(ax, "y", 0)
    legend = [
        Line2D([], [], marker=m, ls="", color=c, markersize=4, label=f"Student {lab}")
        for m, c, lab in TEACHER_STYLE.values()
    ] + [Line2D([], [], marker="o", ls="", color="#cfcec9", markersize=3.5, label="weitere Modelle aus Station 1")]
    ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=5.8,
              columnspacing=1.2, handletextpad=0.3, labelspacing=0.35)  # fmt: skip
    fig.tight_layout(pad=0.4)
    _save(fig, out)


def gain(runs_csv: Path, out: Path) -> None:
    """Paired gain from distillation per student and teacher: point with ± std over the seeds."""
    import matplotlib.pyplot as plt

    df = _runs(runs_csv)
    rows = [(s, t) for s in ("DeiT-Ti", "DeiT-S") for t in ("ViT", "CNN")]
    fig, ax = plt.subplots(figsize=(COLUMN, 1.55))
    ys = [3.3, 2.5, 1.0, 0.2]
    for (student, teacher), y in zip(rows, ys):
        mean, std = _paired_gain(df, student, teacher)
        marker, color, _ = TEACHER_STYLE[teacher]
        ax.hlines(y, mean - std, mean + std, color=color, lw=1.4, zorder=2)
        ax.scatter(mean, y, marker=marker, s=26, color=color, edgecolors="white", linewidths=0.6, zorder=3)
        ax.text(mean + std + 0.06, y, f"{mean:+.2f} pp".replace(".", ","), va="center", fontsize=6, color=INK)
    ax.axvline(0, color=INK_2, lw=0.7, zorder=1)
    ax.set_yticks(ys, [f"{s} · {t}-Teacher" for s, t in rows], fontsize=6)
    ax.set_xlim(-1.0, 2.6)
    ax.set_ylim(-0.4, 3.9)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Gewinn durch Distillation (Prozentpunkte)")
    _comma(ax, "x", 1)
    fig.tight_layout(pad=0.4)
    _save(fig, out)


def sweep_and_data(runs_csv: Path, out: Path) -> None:
    """Left: DeiT-Ti accuracy over alpha x T (seed 1). Right: accuracy over the share of training images."""
    import matplotlib.pyplot as plt
    import numpy as np

    df = _runs(runs_csv)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COLUMN, 1.8), gridspec_kw={"width_ratios": [1, 1.3]})
    alphas, temps = (0.1, 0.5, 0.9), (1, 4, 8)
    grid = np.full((3, 3), np.nan)
    for i, a in enumerate(alphas):
        for j, t in enumerate(temps):
            run = df[df.run == f"ms2_deit_tiny_kd_a{a:g}_t{t}_s1"]
            if len(run):
                grid[i, j] = 100 * run.accuracy.iloc[0]
    base_run = df[df.run == "ms2_deit_tiny_s1"]
    if base_run.empty:
        raise SystemExit("ms2_deit_tiny_s1 missing: run make ms2 first")
    base = 100 * base_run.accuracy.iloc[0]
    lo, hi = np.nanmin(grid), np.nanmax(grid)
    a1.imshow(grid, cmap="Blues", vmin=lo - 0.6 * (hi - lo), vmax=hi)
    for i in range(3):
        for j in range(3):
            v = grid[i, j]
            color = "white" if v > (lo + hi) / 2 else INK
            weight = "bold" if v > base else "normal"
            a1.text(j, i, f"{v:.1f}".replace(".", ","), ha="center", va="center", fontsize=6.2, color=color,
                    fontweight=weight)  # fmt: skip
    a1.set_xticks(range(3), [f"T = {t}" for t in temps])
    a1.set_yticks(range(3), [f"α = {a:g}".replace(".", ",") for a in alphas])
    a1.tick_params(length=0)
    for s in a1.spines.values():
        s.set_visible(False)
    a1.grid(False)
    a1.set_title(f"DeiT-Ti, ein Seed\n(ohne Distillation: {base:.1f} %)".replace(".", ","), fontsize=6, color=INK_2)
    for teacher, name in (("none", "ms2_deit_tiny"), ("ViT", "ms2_deit_tiny_distilled")):
        marker, color, label = TEACHER_STYLE[teacher]
        xs, ys, es = [], [], []
        for share, suffix in ((25, "_frac25"), (50, "_frac50"), (100, "")):
            part = df[df.group == name + suffix]
            xs.append(share)
            ys.append(100 * part.accuracy.mean())
            es.append(100 * part.accuracy.std())
        xs, ys, es = np.array(xs), np.array(ys), np.array(es)
        a2.fill_between(xs, ys - es, ys + es, color=color, alpha=0.15, lw=0)
        a2.plot(xs, ys, color=color, lw=1.1, marker=marker, markersize=3.2, markeredgecolor="white",
                markeredgewidth=0.5, label=label)  # fmt: skip
    a2.set_xticks([25, 50, 100], ["25 %", "50 %", "100 %"])
    a2.set_xlim(18, 107)
    a2.grid(axis="x", visible=False)
    a2.set(xlabel="Anteil der Trainingsbilder", ylabel="Test-Accuracy (%)")
    _comma(a2, "y", 0)
    a2.legend(loc="lower right", fontsize=5.6, handlelength=1.6, borderaxespad=0.2)
    fig.tight_layout(pad=0.4, w_pad=1.0)
    _save(fig, out)


def _f1(runs_dir: Path, group: str):
    """Mean F1 per breed in % over the seeds of ``group`` (``report_tools.per_breed_f1``)."""
    runs = [p for p in sorted(runs_dir.glob(f"{group}_s[0-9]")) if group_of(p.name) == group]
    return 100 * per_breed_f1(runs)


def per_breed(runs_dir: Path, best_json: Path, out: Path) -> None:
    """F1 per breed of the ViT teacher and of DeiT-S with and without distillation (mean over the seeds)."""
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.lines import Line2D

    teacher = json.loads(best_json.read_text())["vit"]["group"]
    df = pd.DataFrame(
        {
            "teacher": _f1(runs_dir, teacher),
            "s": _f1(runs_dir, "ms2_deit_small"),
            "kd": _f1(runs_dir, "ms2_deit_small_distilled"),
        }  # fmt: skip
    ).sort_values("kd")
    fig, ax = plt.subplots(figsize=(COLUMN, 3.4))
    y = list(range(len(df)))
    bully_rows = [i for i, b in enumerate(df.index) if b in BULLY_BREEDS]
    for i in bully_rows:  # one band per row: correct also if the bully breeds are not adjacent
        ax.axhspan(i - 0.5, i + 0.5, color="#f4efe8", lw=0, zorder=0)
    ax.text(100.8, min(bully_rows) - 0.35, "Bully-Rassen", fontsize=6, color=INK_2, style="italic", ha="right",
            va="bottom")  # fmt: skip
    ax.hlines(y, df[["s", "kd"]].min(axis=1), df[["s", "kd"]].max(axis=1), color="#c9c8c3", lw=1.1, zorder=1)
    _, c_none, _ = TEACHER_STYLE["none"]
    _, c_vit, _ = TEACHER_STYLE["ViT"]
    ax.scatter(df.s, y, s=14, marker="o", color=c_none, edgecolors="white", linewidths=0.5, zorder=2)
    ax.scatter(df.kd, y, s=13, marker="s", color=c_vit, edgecolors="white", linewidths=0.5, zorder=3)
    ax.scatter(df.teacher, y, s=24, marker="*", color=TEACHER_MODEL, edgecolors="white", linewidths=0.4, zorder=4)
    ax.set_yticks(y, df.index, fontsize=5.3)
    for tick, breed in zip(ax.get_yticklabels(), df.index):
        tick.set_color(INK)
        if breed in BULLY_BREEDS:
            tick.set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(60, 101.5)
    ax.set_xticks([60, 70, 80, 90, 100])
    ax.set_ylim(-0.7, len(df) - 0.3)
    ax.set_xlabel("F1-Wert (%)")
    _comma(ax, "x", 0)
    handles = [
        Line2D([], [], marker="o", ls="", color=c_none, markersize=3.5, label="DeiT-S ohne Distillation"),
        Line2D([], [], marker="s", ls="", color=c_vit, markersize=3.5, label="DeiT-S mit ViT-Teacher"),
        Line2D([], [], marker="*", ls="", color=TEACHER_MODEL, markersize=5, label="ViT-Teacher"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=5.8,
               columnspacing=1.2, handletextpad=0.2)  # fmt: skip
    fig.subplots_adjust(left=0.37, right=0.97, top=0.93, bottom=0.11)
    _save(fig, out)


SHORT_BULLY = {
    "American Pit Bull Terrier": "Pit Bull",
    "Staffordshire Bull Terrier": "Staffordsh.",
    "American Bulldog": "Am. Bulldog",
    "Boxer": "Boxer",
    "andere": "andere",
}


def _seed_predictions(runs_dir: Path, group: str) -> dict[int, tuple[list[str], list[str]]]:
    """``{seed: (true, predicted)}`` from ``predictions.csv`` of every seed of ``group``."""
    import pandas as pd

    out = {}
    for path in sorted(runs_dir.glob(f"{group}_s[0-9]/predictions.csv")):
        d = pd.read_csv(path)
        out[int(path.parent.name.rsplit("_s", 1)[1])] = (list(d["true"]), list(d["predicted"]))
    return out


CASE_MODELS = (
    ("Teacher", None),
    ("DeiT-S", "ms2_deit_small"),
    ("DeiT-S+KD", "ms2_deit_small_distilled"),
    ("DeiT-Ti", "ms2_deit_tiny"),
    ("DeiT-Ti+KD", "ms2_deit_tiny_distilled"),
)
RIGHT, WRONG = "#1a7a50", "#c0392b"


def _seed_tables(runs_dir: Path, group: str) -> list:
    import pandas as pd

    return [pd.read_csv(p) for p in sorted(runs_dir.glob(f"{group}_s[0-9]/predictions.csv"))]


def _vote(runs_dir: Path, group: str, i: int) -> tuple[str, int, int, float]:
    """Majority prediction of ``group`` for test image ``i``: label, seeds with it, seeds, mean confidence."""
    from collections import Counter

    tables = _seed_tables(runs_dir, group)
    preds = [t.predicted[i] for t in tables]
    label, votes = Counter(preds).most_common(1)[0]
    conf = sum(t.confidence[i] for t in tables if t.predicted[i] == label) / votes
    return label, votes, len(tables), conf


def example_cases(runs_dir: Path, teacher: str, labels: list) -> tuple[list, dict]:
    """Three bully test images, chosen by rule (not by hand), all seeds agreeing:

    1. distillation helps: teacher and DeiT-S + KD right, DeiT-S alone wrong;
    2. distillation copies a teacher error: teacher and DeiT-S + KD give the same wrong breed, DeiT-S right;
    3. all five models give the same wrong breed (true breed not Pit Bull, to show a second confusion).
    Within a rule the image with the highest mean confidence of the decisive model is taken. ``counts`` are
    the numbers of test images per rule over all 25 breeds.
    """
    import numpy as np

    tab = {name: _seed_tables(runs_dir, group or teacher) for name, group in CASE_MODELS}
    true = np.array(labels)
    pred = {m: np.array([t.predicted for t in ts]) for m, ts in tab.items()}
    conf = {m: np.array([t.confidence for t in ts]).mean(0) for m, ts in tab.items()}
    right = {m: (p == true).all(0) for m, p in pred.items()}
    wrong = {m: (p != true).all(0) for m, p in pred.items()}
    same = {m: (p == p[0]).all(0) for m, p in pred.items()}
    teach = pred["Teacher"][0]
    helps = right["Teacher"] & wrong["DeiT-S"] & right["DeiT-S+KD"]
    copies = wrong["Teacher"] & same["Teacher"] & right["DeiT-S"] & (pred["DeiT-S+KD"] == teach).all(0)
    all_wrong = np.all([wrong[m] & same[m] & (pred[m][0] == teach) for m in pred], axis=0)
    bully = np.isin(true, BULLY_BREEDS)
    rules = [
        ("Distillation hilft", helps, "DeiT-S+KD", np.ones_like(bully)),
        ("Teacher-Fehler übernommen", copies, "Teacher", np.ones_like(bully)),
        ("alle Modelle irren", all_wrong, "Teacher", true != BULLY_BREEDS[0]),
    ]
    cases = []
    for title, mask, decisive, extra in rules:
        idx = np.flatnonzero(mask & bully & extra)
        if len(idx) == 0:
            raise ValueError(f"no test image for the rule {title!r}")
        cases.append((title, int(idx[np.argmax(conf[decisive][idx])])))
    counts = {title: int(mask.sum()) for title, mask, _, _ in rules}
    return cases, counts


def bully_confusions(runs_dir: Path, best_json: Path, out: Path) -> None:
    """Left: confusions among the bully breeds (teacher, DeiT-S without / with distillation, summed over
    the seeds, share per true breed). Right: three real test images chosen by ``example_cases`` with the
    prediction of every model (majority over the seeds, seeds with that prediction, mean confidence)."""
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image

    from animal_vit.data import pets_test_images

    teacher = json.loads(best_json.read_text())["vit"]["group"]
    models = [
        ("ViT-Teacher", _seed_predictions(runs_dir, teacher)),
        ("DeiT-S ohne Teacher", _seed_predictions(runs_dir, "ms2_deit_small")),
        ("DeiT-S mit ViT-Teacher", _seed_predictions(runs_dir, "ms2_deit_small_distilled")),
    ]
    cols = [*BULLY_BREEDS, "andere"]
    fig = plt.figure(figsize=(2 * COLUMN + 0.33, 2.35))
    grid = fig.add_gridspec(1, 7, width_ratios=[1, 1, 1, 0.1, 1.25, 1.25, 1.25], wspace=0.2,
                            left=0.07, right=0.995, top=0.86, bottom=0.33)  # fmt: skip
    for k, (name, preds) in enumerate(models):
        true = [y for _, (t, _) in sorted(preds.items()) for y in t]
        pred = [y for _, (_, p) in sorted(preds.items()) for y in p]
        rows = confusion_rows(true, pred, BULLY_BREEDS)
        m = np.array([[100 * rows[a][c] for c in cols] for a in BULLY_BREEDS])
        ax = fig.add_subplot(grid[0, k])
        ax.imshow(m, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m[i, j]
                color = "white" if v > 55 else INK
                weight = "bold" if (i, j) == (0, 1) else "normal"
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=5.2, color=color, fontweight=weight)
        ax.add_patch(plt.Rectangle((0.5, -0.5), 1, 1, fill=False, edgecolor="#eb6834", lw=1.1))
        ax.set_title(name, fontsize=6, color=INK, pad=3)
        ax.set_xticks(range(len(cols)), [SHORT_BULLY[c] for c in cols], rotation=60, ha="right", fontsize=4.8)
        ax.set_yticks(range(len(BULLY_BREEDS)), [SHORT_BULLY[a] for a in BULLY_BREEDS] if k == 0 else [], fontsize=5)
        ax.tick_params(length=0)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)

    # three real test images: what each model predicts in each seed (majority label, seeds, mean confidence)
    paths, labels = pets_test_images()
    cases, counts = example_cases(runs_dir, teacher, labels)
    for k, (title, i) in enumerate(cases):
        ax = fig.add_subplot(grid[0, 4 + k])
        image = Image.open(paths[i]).convert("RGB")
        side = min(image.size)
        left, top = (image.width - side) // 2, (image.height - side) // 2
        ax.imshow(image.crop((left, top, left + side, top + side)).resize((256, 256)))
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(f"{title}\nwahr: {SHORT_BULLY.get(labels[i], labels[i])}", fontsize=5.6, color=INK, pad=3)
        for row, (name, group) in enumerate(CASE_MODELS):
            label, votes, n, conf = _vote(runs_dir, group if group else teacher, i)
            right = label == labels[i]
            ax.text(0.0, -0.08 - 0.135 * row, name, transform=ax.transAxes, ha="left", va="top", fontsize=4.6,
                    color=INK)  # fmt: skip
            mark = "✓" if right else "✗"
            seeds = "" if votes == n else "*"  # * = majority only (not all seeds agree)
            style = {"transform": ax.transAxes, "va": "top", "fontsize": 4.6, "color": RIGHT if right else WRONG,
                     "fontweight": "bold" if right else "normal"}  # fmt: skip
            ax.text(0.37, -0.08 - 0.135 * row, f"{mark} {SHORT_BULLY.get(label, label)}{seeds}", ha="left", **style)
            ax.text(1.0, -0.08 - 0.135 * row, f"{conf:.2f}".replace(".", ","), ha="right", **style)
    print("example cases (images, all 25 breeds):", counts)
    fig.savefig(out, dpi=400)
    plt.close(fig)


def curves(runs_dir: Path, out: Path) -> None:
    """Validation accuracy per epoch of both students with and without distillation (mean over the seeds)."""
    import matplotlib.pyplot as plt
    import pandas as pd

    rows = []
    for (student, teacher), group in GROUPS.items():
        if teacher == "CNN":
            continue
        for run in sorted(runs_dir.glob(f"{group}_s[0-9]")):
            if group_of(run.name) != group:
                continue
            for entry in json.loads((run / "history.json").read_text()):
                if "eval_accuracy" in entry:
                    rows.append({"student": student, "teacher": teacher, "epoch": round(entry["epoch"]),
                                 "acc": entry["eval_accuracy"]})  # fmt: skip
    df = pd.DataFrame(rows).groupby(["student", "teacher", "epoch"]).acc.mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 1.75), sharey=True)
    for ax, student in zip(axes, ("DeiT-Ti", "DeiT-S")):
        for teacher in ("none", "ViT"):
            part = df[(df.student == student) & (df.teacher == teacher)]
            marker, color, label = TEACHER_STYLE[teacher]
            ax.plot(part.epoch, 100 * part.acc, color=color, lw=1.1, marker=marker, markersize=2.6,
                    markeredgecolor="white", markeredgewidth=0.4, label=label)  # fmt: skip
        ax.set_title(student, fontsize=6.5, color=INK, fontweight="bold")
        ax.set_xlabel("Epoche")
        last = int(df.epoch.max())
        ax.set_xticks([1, *range(4, last + 1, 4)])
        ax.grid(axis="x", visible=False)
    axes[0].set(ylabel="Validation-Accuracy (%)", ylim=(50, 100))
    _comma(axes[0], "y", 0)
    axes[1].legend(loc="lower right", fontsize=5.6, handlelength=1.6)
    fig.tight_layout(pad=0.4, w_pad=0.6)
    _save(fig, out)


def tensorboard_curves(runs_dir: Path, out: Path) -> None:
    """Validation cross-entropy and ECE per epoch from the TensorBoard logs (``runs/*/tensorboard``) of both
    students without and with the ViT teacher, mean over the seeds. Only epochs that every seed reached are
    drawn (early stopping ends the seeds at different epochs)."""
    import matplotlib.pyplot as plt
    import numpy as np
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    tags = (("eval/cross_entropy", "Validation-Cross-Entropy"), ("eval/ece", "Validation-ECE"))
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 1.7))
    for student, dash in (("DeiT-Ti", (0, (3, 1.5))), ("DeiT-S", "solid")):
        for teacher in ("none", "ViT"):
            curves = {tag: [] for tag, _ in tags}
            for run in sorted(runs_dir.glob(f"{GROUPS[(student, teacher)]}_s[0-9]")):
                if group_of(run.name) != GROUPS[(student, teacher)]:
                    continue
                events = EventAccumulator(str(run / "tensorboard"), size_guidance={"scalars": 0})
                events.Reload()
                for tag in curves:
                    curves[tag].append([e.value for e in events.Scalars(tag)])
            marker, color, label = TEACHER_STYLE[teacher]
            for ax, (tag, _) in zip(axes, tags):
                n = min(len(c) for c in curves[tag])
                mean = np.mean([c[:n] for c in curves[tag]], axis=0)
                ax.plot(range(1, n + 1), mean, color=color, ls=dash, lw=1.0, label=f"{student}, {label}")
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

    yticks = ((0.2, 0.5, 1, 2), (0.02, 0.05, 0.1, 0.2, 0.5))
    for ax, (_, title), ticks in zip(axes, tags, yticks):
        ax.set_title(title, fontsize=6.3, color=INK)
        ax.set_xlabel("Epoche")
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks(range(1, 10, 2))
        ax.grid(axis="x", visible=False)
    _comma(axes[0], "y", 1)
    _comma(axes[1], "y", 2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=5.2, frameon=False, handlelength=2.2)
    fig.tight_layout(pad=0.4, w_pad=0.8, rect=(0, 0.2, 1, 1))
    _save(fig, out)


def main() -> None:
    """Write every station-2 paper figure to ``--out``."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=RUNS_DIR)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "paper" / "ms2")
    args = parser.parse_args()
    _look()
    args.out.mkdir(parents=True, exist_ok=True)
    runs_csv, best = RESULTS_DIR / "ms2" / "runs.csv", RESULTS_DIR / "ms1" / "best_models.json"
    size(runs_csv, RESULTS_DIR / "ms1" / "methods.csv", best, args.out / "groesse.png")
    gain(runs_csv, args.out / "gewinn.png")
    sweep_and_data(runs_csv, args.out / "parameter_daten.png")
    per_breed(args.runs, best, args.out / "f1_je_rasse.png")
    curves(args.runs, args.out / "lernkurven.png")
    tensorboard_curves(args.runs, args.out / "tensorboard_kalibrierung.png")
    bully_confusions(args.runs, best, args.out / "bully_verwechslungen.png")
    print("figures written to", args.out)


if __name__ == "__main__":
    main()
