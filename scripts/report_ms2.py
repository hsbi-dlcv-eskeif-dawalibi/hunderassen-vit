"""Station 2 report ("Compression"): everything needed for the paper, from ``runs/ms2_*``.

Runs are classified from their ``config.json`` (student, teacher family, alpha, T, share of
training data), so run names do not matter. Comparisons with and without distillation are
paired by seed (student seed k distils from teacher seed k).

Output in ``results/ms2/``:

``REPORT.md``                 tables, paired distillation gains, hypotheses Q1-Q6 (as in the paper) (start here)
``runs.csv``                  one row per run
``tables.tex``                LaTeX rows of the main table for the paper
``accuracy_vs_params.png``    accuracy vs. model size; arrows: without -> with distillation
``kd_gain.png``               gain from distillation per student and teacher (paired, mean ± std)
``kd_sweep.png``              accuracy over alpha x T (DeiT-Ti)
``data_efficiency.png``       accuracy vs. share of training data, with and without distillation
``speed_accuracy.png``        accuracy vs. latency of teacher and students
``per_breed_kd_gain.png``     F1 change per breed through distillation (DeiT-Ti)
``validation_curves.png``     validation accuracy per epoch, with and without distillation

Example::

    python scripts/report_ms2.py      # runs/ms2_*, teachers from results/ms1/best_models.json (make best-models)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

from animal_vit.distillation_analysis import (
    BULLY_BREEDS,
    STUDENTS,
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
from animal_vit.paths import RESULTS_DIR, RUNS_DIR
from animal_vit.report_tools import (
    STYLES,
    aggregate,
    base_row,
    cell,
    decimal_comma,
    delta_text,
    figure,
    is_missing,
    load_json,
    md_table,
    paired_delta,
    paired_stats,
    per_breed_f1,
    pm,
    save,
    validation_curve_rows,
)

FAMILY_NAMES = {"vit": "ViT", "cnn": "CNN"}
#: Row labels of the teachers in the LaTeX table of the paper.
TEACHER_TEX_LABELS = {"ViT": "ViT-Teacher (ViT-B/16, LoRA)", "CNN": "CNN-Teacher (ConvNeXt-T)"}
MAIN_ALPHA, MAIN_T = 0.5, 4.0


def read_run(run: Path) -> dict | None:
    """One row per finished station-2 run, classified from its ``config.json`` (names do not matter).

    ``cond`` is the condition key ``"<student> | <teacher>[ a=<alpha> T=<T>] | <share>%[ | sweep]"``;
    runs with the same key are the seeds of one condition.
    """
    row = base_row(run)
    if row is None:
        return None
    cfg = load_json(run / "config.json")
    kd = cfg.get("distillation", {})
    fam = teacher_family(kd.get("teacher"))
    row.update(
        student=student_of(row["checkpoint"]),
        teacher=fam,
        teacher_run=kd.get("teacher"),
        alpha=kd.get("alpha") if fam != "none" else None,
        T=kd.get("temperature") if fam != "none" else None,
        fraction=cfg.get("data", {}).get("train_fraction", 1.0),
        epochs=cfg.get("training", {}).get("epochs"),
    )
    a = "" if fam == "none" else f" a={row['alpha']:g} T={row['T']:g}"
    # Sweep runs (make ms2-kd-sweep) form their own group, even when alpha/T equal the main setting,
    # so that seed 1 is not counted twice in the main comparison.
    row["sweep"] = "_kd_a" in run.name
    sweep = " | sweep" if row["sweep"] else ""
    row["cond"] = f"{row['student']} | {fam}{a} | {int(round(100 * row['fraction']))}%{sweep}"
    return row


def label(student: str, teacher: str) -> str:
    """English label for the overview figures and REPORT.md."""
    return f"{student} (no KD)" if teacher == "none" else f"{student} + KD ({teacher} teacher)"


def tex_label(student: str, teacher: str) -> str:
    """German row label for the LaTeX table of the (German) paper."""
    return f"{student} ohne Distillation" if teacher == "none" else f"{student} mit {teacher}-Teacher"


def teacher_table_rows(tsum, teachers: dict, t_acc, t_params) -> tuple[list[list], list[str]]:
    """Rows of the two teachers (reference rows) for REPORT.md and for the LaTeX table of the paper.

    Teachers come first, ViT before CNN; the LaTeX rows end with a rule that separates them from the students.
    ``t_acc`` and ``t_params`` are accuracy and parameters of the ViT teacher, the base of the last two columns.
    """
    table, tex = [], []
    for fam in sorted(tsum.index, key=lambda f: f != "ViT"):
        r = tsum.loc[fam]
        params = r.get("total_params_mean")
        rel_text, comp_text = "-", "-"
        if not is_missing(t_acc) and not is_missing(params):
            rel, comp = teacher_reference(r["accuracy_mean"], params, t_acc, t_params)
            rel_text, comp_text = f"{100 * rel:.1f} %", f"{comp:.1f}×"
        row = [
            f"**Teacher {fam}** (`{teachers[fam.lower()]['group']}`)",
            pm(r["accuracy_mean"], r["accuracy_std"]),
            pm(r["f1_macro_mean"], r["f1_macro_std"]),
            pm(r.get("ece_mean"), r.get("ece_std"), 1, 3),
            "-" if is_missing(params) else f"{params / 1e6:.1f}",
            rel_text,
            comp_text,
        ]
        table.append(row)
        # In the paper the ViT teacher counts after merging the LoRA adapters (as in the cost table).
        deployed = r.get("params_m_mean")
        tex_row = list(row)
        if not is_missing(deployed):
            tex_row[4] = f"{deployed:.1f}"
        cells = [str(x).replace("±", r"$\pm$").replace("%", r"\%").replace("×", r"$\times$") for x in tex_row]
        tex.append(" & ".join([TEACHER_TEX_LABELS[fam], *(decimal_comma(c) for c in cells[1:])]) + r" \\")
    tex.append(r"\midrule")
    return table, tex


def main() -> None:
    """Write ``REPORT.md``, ``runs.csv``, ``tables.tex`` and the figures of station 2 to ``--out``."""
    import pandas as pd

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "ms2")
    parser.add_argument(
        "--teachers",
        type=Path,
        default=None,
        help="teacher choice from select_teacher.py (default: <out>/../ms1/best_models.json)",
    )
    args = parser.parse_args()

    runs = args.runs or sorted(args.runs_dir.glob("ms2_*"))
    rows = [r for r in (read_run(run) for run in runs) if r]
    if not rows:
        raise SystemExit("no finished station-2 runs found")
    df = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "runs.csv", index=False)
    by_cond = aggregate(df, "cond")

    # Next to the station-1 results of the same results root (results/ or runs_smoke/results under make smoke).
    teachers_file = args.teachers or args.out.parent / "ms1" / "best_models.json"
    teachers = load_json(teachers_file) if teachers_file.exists() else {}
    if not teachers:
        print(f"WARNING: {teachers_file} missing (make best-models): report without teacher rows", file=sys.stderr)
    # Run paths in best_models.json are relative to the repository ("runs/<name>"): look them up in --runs-dir.
    for info in teachers.values():
        info["runs"] = {s: str(args.runs_dir / Path(p).name) for s, p in info["runs"].items()}
    warnings = pairing_warnings(df, teachers)
    for w in warnings:
        print("WARNING:", w, file=sys.stderr)
    teacher_rows = []
    for fam, info in teachers.items():
        for path in info["runs"].values():
            r = base_row(Path(path))
            if r:
                r.update(teacher=FAMILY_NAMES[fam], group=info["group"])
                teacher_rows.append(r)
    tdf = pd.DataFrame(teacher_rows) if teacher_rows else None
    # Station-1 methods as reference ("compare with station 1"); augmentation ablations excluded.
    s1_rows = [r for r in (base_row(p) for p in sorted(args.runs_dir.glob("ms1_*_s*")) if "_aug_" not in p.name) if r]
    s1 = aggregate(pd.DataFrame(s1_rows), "group") if s1_rows else None
    tsum = aggregate(tdf, "teacher") if tdf is not None else None

    def cond(student, teacher="none", alpha=MAIN_ALPHA, T=MAIN_T, frac=100):
        a = "" if teacher == "none" else f" a={alpha:g} T={T:g}"
        return f"{student} | {teacher}{a} | {frac}%"

    present = [s for s in STUDENTS.values() if cond(s) in by_cond.index]
    lines = [
        '# Station 2 "Compression": report',
        "",
        f"{len(df)} runs. Values: test split of the 25 dog breeds, mean ± std over seeds.",
        "",
    ]

    # ------------------------------------------------------------------ teacher choice
    lines += ["## 1. Teacher from station 1 (chosen automatically)", ""]
    if teachers:
        lines += ["Selection by **validation** accuracy (mean over seeds); the test set remains untouched.", ""]
        for fam, info in teachers.items():
            lines += [
                f"- **{FAMILY_NAMES[fam]}-Teacher:** `{info['group']}` "
                f"(Validation {100 * info['val_accuracy_mean']:.2f} %, Test {100 * info['test_accuracy_mean']:.2f} %)"
            ]
        vit = teachers.get("vit")
        if vit:
            lines += [
                "",
                *md_table(
                    ["Rank", "Station 1 ViT method", "Validation acc (%)", "Seeds"],
                    [
                        (i + 1, f"`{r['group']}`", f"{100 * r['val_accuracy_mean']:.2f}", r["seeds"])
                        for i, r in enumerate(vit["ranking"])
                    ],
                ),
            ]
    else:
        lines += ["`best_models.json` is missing (run `make best-models` first)."]
    lines += [""]

    # ------------------------------------------------------------------ main table
    lines += ["## 2. Main table: students with and without distillation", ""]
    table, tex = [], ["% Generated by scripts/report_ms2.py"]
    t_acc = tsum.loc["ViT", "accuracy_mean"] if tsum is not None and "ViT" in tsum.index else None
    t_params = tsum.loc["ViT", "total_params_mean"] if tsum is not None and "ViT" in tsum.index else None
    if tsum is not None:
        teacher_md, teacher_tex = teacher_table_rows(tsum, teachers, t_acc, t_params)
        table += teacher_md
        tex += teacher_tex
    for s in present:
        for fam in ("none", "ViT", "CNN"):
            c = cond(s, fam)
            if c not in by_cond.index:
                continue
            r = by_cond.loc[c]
            ret = "-" if is_missing(t_acc) else f"{100 * r['accuracy_mean'] / t_acc:.1f} %"
            comp = "-" if is_missing(t_params) else f"{t_params / r['total_params_mean']:.1f}×"
            row = [
                label(s, fam),
                cell(by_cond, c, "accuracy"),
                cell(by_cond, c, "f1_macro"),
                cell(by_cond, c, "ece", 1, 3),
                f"{r['total_params_mean'] / 1e6:.1f}",
                ret,
                comp,
            ]
            table.append(row)
            cells = [str(x).replace("±", r"$\pm$").replace("%", r"\%").replace("×", r"$\times$") for x in row]
            tex.append(" & ".join([tex_label(s, fam), *(decimal_comma(c) for c in cells[1:])]) + r" \\")
    lines += md_table(
        ["Model", "Acc (%)", "Macro-F1 (%)", "ECE", "Parameters (M)", "Acc relative to ViT teacher",
         "Compression vs. ViT teacher"],
        table,
    )  # fmt: skip
    merged = tsum.loc["ViT"].get("params_m_mean") if tsum is not None and "ViT" in tsum.index else None
    merged_txt = "" if is_missing(merged) else f"{merged:.1f}"
    lines += [
        "",
        "Parameters of the teachers during training (LoRA adapters included)"
        + ("." if is_missing(merged) else f"; after merging, the ViT teacher has {merged_txt} M (section 6)."),
    ]
    (args.out / "tables.tex").write_text("\n".join(tex) + "\n")

    # ------------------------------------------------------------------ paired gains
    if s1 is not None:
        lines += ["", "### Comparison with station 1 (all adaptation methods, same test split)", ""]
        ref = []
        for g in s1.sort_values("accuracy_mean", ascending=False).index:
            r = s1.loc[g]
            tot = r.get("total_params_mean")
            ref.append(
                [
                    f"`{g}`",
                    pm(r["accuracy_mean"], r["accuracy_std"]),
                    pm(r["f1_macro_mean"], r["f1_macro_std"]),
                    "-" if is_missing(tot) else f"{tot / 1e6:.1f}",
                    "-" if is_missing(r.get("trainable_params_mean")) else f"{r['trainable_params_mean'] / 1e6:.3f}",
                ]
            )
        lines += md_table(
            ["Station 1 method", "Acc (%)", "Macro-F1 (%)", "Parameters at deployment (M)", "trainable (M)"], ref
        )
        lines += [
            "",
            "Parameters during training; LoRA adapters are merged afterwards, "
            "at deployment every ViT-B method has 85.8 M.",
        ]

    lines += ["", "## 3. Gain from distillation (paired by seed)", ""]
    gains = {}
    for s in present:
        for fam in ("ViT", "CNN"):
            if cond(s, fam) in by_cond.index:
                d = paired_delta(df.assign(group=df["cond"]), cond(s), cond(s, fam))
                gains[(s, fam)] = d
                lines += [f"- **{s}, {fam} teacher:** {delta_text(d)}"]
    lines += ["", '"> 2·SE": mean difference larger than two standard errors of the paired differences.']

    # ------------------------------------------------------------------ figures: size and gains
    fig, ax = figure(6.8, 4.4)
    if tsum is not None:
        for fam, marker in (("ViT", "*"), ("CNN", "P")):
            if fam in tsum.index:
                r = tsum.loc[fam]
                ax.errorbar(
                    r["total_params_mean"] / 1e6,
                    100 * r["accuracy_mean"],
                    yerr=0 if is_missing(r["accuracy_std"]) else 100 * r["accuracy_std"],
                    fmt=marker,
                    markersize=13,
                    color="black" if fam == "ViT" else "grey",
                    label=f"Teacher {fam} ({teachers[fam.lower()]['group'].removeprefix('ms1_')})",
                )
    colors = {"none": "tab:blue", "ViT": "tab:orange", "CNN": "tab:green"}
    markers = {"none": "o", "ViT": "s", "CNN": "^"}
    for s in present:
        pts = {}
        for fam in ("none", "ViT", "CNN"):
            c = cond(s, fam)
            if c in by_cond.index:
                r = by_cond.loc[c]
                x, y = r["total_params_mean"] / 1e6, 100 * r["accuracy_mean"]
                pts[fam] = (x, y)
                ax.errorbar(
                    x,
                    y,
                    yerr=100 * (0 if is_missing(r["accuracy_std"]) else r["accuracy_std"]),
                    fmt=markers[fam],
                    color=colors[fam],
                    markersize=8,
                    capsize=3,
                    label=label("student", fam).replace("student", "Student") if s == present[0] else None,
                )
        for fam, style in (("ViT", "-"), ("CNN", "--")):
            if "none" in pts and fam in pts and pts[fam] != pts["none"]:
                ax.annotate(
                    "",
                    xy=pts[fam],
                    xytext=pts["none"],
                    arrowprops=dict(arrowstyle="->", color=colors[fam], linestyle=style),
                )
        if "none" in pts:
            ax.annotate(s, pts["none"], textcoords="offset points", xytext=(6, -12), fontsize=8)
    if s1 is not None:
        first = True
        for g in s1.index:
            r = s1.loc[g]
            if is_missing(r.get("total_params_mean")):
                continue
            ax.scatter(
                r["total_params_mean"] / 1e6,
                100 * r["accuracy_mean"],
                s=18,
                color="lightgrey",
                edgecolor="grey",
                zorder=1,
                label="station-1 methods" if first else None,
            )
            first = False
    ax.set_xscale("log")
    ax.set(
        xlabel="parameters (millions, log scale)",
        ylabel="test accuracy (%)",
        title="Compression: accuracy vs. model size",
    )
    ax.legend(fontsize=7, loc="lower right")
    save(fig, args.out / "accuracy_vs_params.png")

    if gains:
        fig, ax = figure(5.5, 3.6)
        keys = list(gains)
        vals = [100 * gains[k]["mean"] for k in keys]
        errs = [0 if is_missing(gains[k]["std"]) else 100 * gains[k]["std"] for k in keys]
        ax.bar(
            range(len(keys)),
            vals,
            yerr=errs,
            capsize=4,
            color=[colors[k[1]] for k in keys],
            edgecolor="black",
            hatch=None,
        )
        ax.axhline(0, color="black", linewidth=0.8)
        for i, (v, e) in enumerate(zip(vals, errs)):
            ax.text(
                i,
                v + (e if v >= 0 else -e) + (0.3 if v >= 0 else -0.3),
                f"{v:+.2f}",
                ha="center",
                va="bottom" if v >= 0 else "top",
                fontsize=8,
            )
        lo = min(0, *(v - e for v, e in zip(vals, errs)))
        hi = max(0, *(v + e for v, e in zip(vals, errs)))
        pad = 0.25 * ((hi - lo) or 1)
        ax.set_ylim(lo - pad, hi + pad)  # room for the value labels
        ax.set_xticks(
            range(len(keys)), [f"{s}\n{fam} teacher\n(n={gains[(s, fam)]['n']})" for s, fam in keys], fontsize=8
        )
        ax.set(ylabel="Δ accuracy with KD (pp)", title="Gain from distillation (paired by seed)")
        save(fig, args.out / "kd_gain.png")

    # ------------------------------------------------------------------ sweep
    # All seed-1 DeiT-Ti runs with the ViT teacher: the sweep grid plus the main run (alpha 0.5, T 4). One run
    # per cell: a sweep run wins over the main run with the same alpha and T (the two are the same setting).
    sweep = df[(df.student == "DeiT-Ti") & (df.teacher == "ViT") & (df.fraction == 1.0) & (df.seed == 1)]
    sweep = sweep.sort_values("sweep", ascending=False).drop_duplicates(["alpha", "T"])
    lines += ["", "## 4. Distillation parameters α × T (DeiT-Ti, ViT teacher, seed 1)", ""]
    best_T, t_clear = None, False
    if len(sweep) > 1:
        pivot = sweep.pivot_table(index="alpha", columns="T", values="accuracy", aggfunc="mean")
        base = df[(df.student == "DeiT-Ti") & (df.teacher == "none") & (df.fraction == 1.0) & (df.seed == 1)]
        ref = f" (without KD: {100 * base.accuracy.mean():.2f} %)" if len(base) else ""
        ref_en = f"\n(without KD: {100 * base.accuracy.mean():.2f} %)" if len(base) else ""
        lines += [
            f"Test accuracy in %{ref}:",
            "",
            *md_table(
                ["α \\ T", *[f"T={t:g}" for t in pivot.columns]],
                [
                    [f"α={a:g}", *[("-" if is_missing(v) else f"{100 * v:.2f}") for v in pivot.loc[a]]]
                    for a in pivot.index
                ],
            ),
        ]
        t_means = pivot.mean(axis=0).sort_values(ascending=False)
        best_T = t_means.index[0]
        # The T effect counts only if the best T beats the runner-up by more than the seed spread of DeiT-Ti.
        ref_std = df[(df.student == "DeiT-Ti") & (df.teacher == "none") & (df.fraction == 1.0)].accuracy.std()
        t_clear = len(t_means) > 1 and t_means.iloc[0] - t_means.iloc[1] > (0 if is_missing(ref_std) else ref_std)
        fig, ax = figure(4.6, 3.6)
        ax.grid(False)
        im = ax.imshow(100 * pivot.values, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(pivot.columns)), [f"T={t:g}" for t in pivot.columns])
        ax.set_yticks(range(len(pivot.index)), [f"α={a:g}" for a in pivot.index])
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                v = pivot.values[i, j]
                if not is_missing(v):
                    ax.text(j, i, f"{100 * v:.1f}", ha="center", va="center", color="white", fontsize=9)
        fig.colorbar(im, ax=ax, label="test accuracy (%)")
        ax.set_title("DeiT-Ti: distillation weight α and temperature T" + ref_en, fontsize=9)
        save(fig, args.out / "kd_sweep.png")
    else:
        lines += ["(no sweep runs yet, `make ms2-kd-sweep`)"]

    # ------------------------------------------------------------------ data efficiency
    lines += ["", "## 5. Amount of data: does distillation help more with little data? (DeiT-Ti)", ""]
    data_rows, frac_gain = [], {}
    fractions = sorted({int(round(100 * f)) for f in df.fraction.dropna()})
    fig, ax = figure(5.5, 3.8)
    for i, fam in enumerate(("none", "ViT")):
        xs, ys, es = [], [], []
        for frac in fractions:
            c = cond("DeiT-Ti", fam, frac=frac)
            if c in by_cond.index:
                r = by_cond.loc[c]
                xs.append(frac)
                ys.append(100 * r["accuracy_mean"])
                es.append(0 if is_missing(r["accuracy_std"]) else 100 * r["accuracy_std"])
        if xs:
            marker, ls = STYLES[i]
            ax.errorbar(
                xs, ys, yerr=es, marker=marker, linestyle=ls, capsize=3, label=label("DeiT-Ti", fam), color=colors[fam]
            )
    for frac in fractions:
        d = paired_delta(df.assign(group=df["cond"]), cond("DeiT-Ti", frac=frac), cond("DeiT-Ti", "ViT", frac=frac))
        if d:
            frac_gain[frac] = d
            n_img = df[df.cond == cond("DeiT-Ti", frac=frac)].n_train.mean()
            data_rows.append(
                [
                    f"{frac} %",
                    "-" if is_missing(n_img) else int(n_img),
                    cell(by_cond, cond("DeiT-Ti", frac=frac), "accuracy"),
                    cell(by_cond, cond("DeiT-Ti", "ViT", frac=frac), "accuracy"),
                    delta_text(d),
                ]
            )
    if data_rows:
        lines += md_table(["Training data", "Images", "without KD (%)", "with KD (%)", "Gain"], data_rows)
        ax.set_xticks(fractions, [f"{f} %" for f in fractions])
        ax.set(xlabel="share of training images", ylabel="test accuracy (%)", title="DeiT-Ti: data efficiency")
        ax.legend(fontsize=8)
        save(fig, args.out / "data_efficiency.png")
    else:
        lines += ["(no runs yet, `make ms2-data`)"]

    # ------------------------------------------------------------------ speed / cost
    lines += ["", "## 6. Cost: parameters, GFLOPs, latency (batch 1 and 32)", ""]
    cost = []
    eff_rows = []
    if tdf is not None:
        eff_rows += [(f"Teacher {r['teacher']}", r) for r in teacher_rows if not is_missing(r.get("latency_ms"))]
    for r in rows:
        if not is_missing(r.get("latency_ms")) and r["fraction"] == 1.0 and (r["teacher"] == "none"):
            eff_rows.append((r["student"], r))
    seen = set()
    fig, ax = figure(5.5, 3.8)
    for name, r in eff_rows:
        if name in seen:
            continue
        seen.add(name)
        bs32 = r.get("latency_ms_bs32")
        cost.append(
            [
                name,
                "-" if is_missing(r.get("params_m")) else f"{r['params_m']:.1f}",
                "-" if is_missing(r.get("gflops")) else f"{r['gflops']:.2f}",
                f"{r['latency_ms']:.2f}",
                "-" if is_missing(bs32) else f"{bs32:.2f}",
            ]
        )
        acc_key = cond(name, "ViT") if name in STUDENTS.values() else None
        fam = name.removeprefix("Teacher ")
        if acc_key in by_cond.index:
            acc = by_cond.loc[acc_key, "accuracy_mean"]
        elif tsum is not None and fam in tsum.index:
            acc = tsum.loc[fam, "accuracy_mean"]  # teachers: mean over seeds, like the students
        else:
            acc = r["accuracy"]
        ax.scatter(r["latency_ms"], 100 * acc, s=60)
        ax.annotate(
            name + (" + KD" if acc_key in by_cond.index else ""),
            (r["latency_ms"], 100 * acc),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=8,
        )
    if cost:
        lines += md_table(["Model", "Parameters (M)", "GFLOPs", "Latency BS 1 (ms)", "Latency BS 32 (ms)"], cost)
        ax.set(
            xlabel="latency per image (ms, batch 1)",
            ylabel="test accuracy (%, mean over seeds)",
            title="Speed vs. accuracy (teachers; students with ViT-teacher KD)",
        )
        save(fig, args.out / "speed_accuracy.png")
    else:
        lines += ["(no `efficiency.json` yet, `make ms2-benchmark`)"]

    # ------------------------------------------------------------------ per breed
    lines += ["", "## 7. Which breeds gain from distillation? (DeiT-Ti)", ""]
    paths = {p.name: p for p in runs}

    def runs_of(c):
        return [paths[n] for n in df[df.cond == c].run if n in paths]

    breed_diff = None
    f_none, f_kd = per_breed_f1(runs_of(cond("DeiT-Ti"))), per_breed_f1(runs_of(cond("DeiT-Ti", "ViT")))
    if f_none is not None and f_kd is not None:
        diff = (f_kd - f_none).dropna().sort_values()
        breed_diff = diff
        gains_b, losses_b = diff[diff > 0].tail(5)[::-1], diff[diff < 0].head(5)
        lines += [
            "Largest gains: " + (", ".join(f"{b} ({100 * v:+.1f} pp)" for b, v in gains_b.items()) or "none"),
            "",
            "Largest losses: " + (", ".join(f"{b} ({100 * v:+.1f} pp)" for b, v in losses_b.items()) or "none"),
        ]
        fig, ax = figure(6.0, 6.5)
        ax.barh(range(len(diff)), 100 * diff.values, color=["tab:red" if v < 0 else "tab:green" for v in diff.values])
        ax.set_yticks(range(len(diff)), diff.index, fontsize=7)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set(xlabel="Δ F1 with KD (pp)", title="DeiT-Ti: per-breed F1 change through distillation")
        save(fig, args.out / "per_breed_kd_gain.png")

    lines += teacher_transfer_section(df, paths, teachers, cond, args.runs_dir)

    # ------------------------------------------------------------------ curves
    curve_runs = [
        paths[n]
        for n in df[
            (df.fraction == 1.0)
            & ~df.sweep
            & ((df.teacher == "none") | ((df.teacher == "ViT") & (df.alpha == MAIN_ALPHA) & (df["T"] == MAIN_T)))
        ].run
        if n in paths
    ]
    by_run = {r["run"]: r for r in rows}
    curve = validation_curve_rows(curve_runs, lambda p: label(by_run[p.name]["student"], by_run[p.name]["teacher"]))
    if curve:
        cdf = pd.DataFrame(curve).groupby(["label", "epoch"])["acc"].mean().reset_index()
        fig, ax = figure(6.0, 3.8)
        for (lab, part), (marker, ls) in zip(cdf.groupby("label"), STYLES):
            ax.plot(part["epoch"], 100 * part["acc"], marker=marker, linestyle=ls, markersize=4, label=lab)
        from matplotlib.ticker import MaxNLocator

        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set(xlabel="epoch", ylabel="validation accuracy (%)", title="Validation accuracy (mean over seeds)")
        ax.legend(fontsize=7)
        save(fig, args.out / "validation_curves.png")

    # ------------------------------------------------------------------ hypotheses
    lines += ["", "## 8. Hypotheses (checked automatically)", ""]

    def verdict(d, positive=True):
        if not d:
            return "open (runs missing)"
        good = d["mean"] > 0 if positive else d["mean"] < 0
        if good and d["significant"]:
            return "confirmed"
        return "a tendency, but within the noise" if good else "not confirmed"

    g_ti, g_s = gains.get(("DeiT-Ti", "ViT")), gains.get(("DeiT-S", "ViT"))
    lines += [f"- **Q1** Distillation improves both students: DeiT-Ti {verdict(g_ti)}, DeiT-S {verdict(g_s)}."]
    if g_ti and g_s:
        lines += [
            f"- **Q2** Gain larger for the smaller student: {compare_independent(g_ti, g_s)} "
            f"(DeiT-Ti {100 * g_ti['mean']:+.2f} vs. DeiT-S {100 * g_s['mean']:+.2f} pp)."
        ]
    s_kd = cond("DeiT-S", "ViT")
    if not is_missing(t_acc) and not is_missing(t_params) and s_kd in by_cond.index:
        gap = 100 * (t_acc - by_cond.loc[s_kd, "accuracy_mean"])
        lines += [
            f"- **Q3** DeiT-S + KD less than 3 pp below the teacher: {'yes' if gap < 3 else 'no'} "
            f"(gap {gap:.2f} pp with {t_params / by_cond.loc[s_kd, 'total_params_mean']:.1f}× fewer parameters)."
        ]
    if best_T is not None:
        lines += [
            f"- **Q4** A medium temperature is best: the best temperature on average over α is T = {best_T:g} "
            f"({'confirmed' if best_T == MAIN_T and t_clear else 'not confirmed'}"
            f"{'' if t_clear else ', gap to the second-best temperature smaller than the spread across seeds'}; "
            "single seed)."
        ]
    teacher_diff = {}
    for s in present:
        dv, dc = gains.get((s, "ViT")), gains.get((s, "CNN"))
        if dv and dc:
            # Both gains share the runs without teacher: compare the two teachers directly, paired by seed.
            d = paired_delta(df.assign(group=df["cond"]), cond(s, "ViT"), cond(s, "CNN"))
            teacher_diff[s] = d
            lines += [
                f"- **Q5** CNN teacher better than ViT teacher ({s}): CNN minus ViT {delta_text(d)} "
                f"(gain CNN {100 * dc['mean']:+.2f} pp, ViT {100 * dv['mean']:+.2f} pp)."
            ]
    if 100 in frac_gain:
        for small in sorted(f for f in frac_gain if f < 100):
            lines += [
                f"- **Q6** Distillation helps more with {small} % of the data than with 100 %: "
                f"{compare_independent(frac_gain[small], frac_gain[100])} "
                f"({small} %: {100 * frac_gain[small]['mean']:+.2f} pp, 100 %: {100 * frac_gain[100]['mean']:+.2f} pp)."
            ]

    latency = {row[0]: float(row[3]) for row in cost}
    max_epochs = int(df.epochs.max()) if "epochs" in df and not df.epochs.isna().all() else None
    lines += interpretation(
        gains, teacher_diff, by_cond, cond, t_acc, t_params, tsum, best_T, t_clear, frac_gain, breed_diff, latency,
        max_epochs,
    )  # fmt: skip
    if warnings:
        lines += ["", "## Notes on the student/teacher pairing", "", *(f"- {w}" for w in warnings)]

    lines += [
        "",
        "## Files",
        "",
        "- `accuracy_vs_params.png`: core figure (size vs. accuracy, arrow = effect of distillation)",
        "- `kd_gain.png`: gain from distillation per student and teacher",
        "- `kd_sweep.png`, `data_efficiency.png`, `speed_accuracy.png`, `per_breed_kd_gain.png`, "
        "`validation_curves.png`",
        "- `tables.tex`: rows of the main table for the paper (German), `runs.csv`: all runs",
    ]
    (args.out / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out / 'REPORT.md'}")


def _predictions(run: Path):
    """``(true, predicted)`` class names of a run's ``predictions.csv`` (``None`` if missing)."""
    import pandas as pd

    path = run / "predictions.csv"
    if not path.exists():
        return None
    d = pd.read_csv(path)
    return list(d["true"]), list(d["predicted"])


def teacher_transfer_section(df, paths: dict, teachers: dict, cond, runs_dir: Path) -> list[str]:
    """Report section 7.1-7.3: per image, what does a student take over from the ViT teacher?

    Paired by seed (student seed k vs. teacher seed k, both on the same test images): how many of the
    teacher's errors the student repeats, where the distillation gain comes from (bully breeds vs. the
    rest) and the confusions among the bully breeds.
    """
    vit = teachers.get("vit")
    if not vit:
        return []
    lines = ["", "### 7.1 Does the student inherit the teacher's errors? (paired per seed)", ""]
    # Predictions of the teacher each student actually learned from (seed k -> teacher seed k), looked up in
    # --runs-dir; the teachers in best_models.json only fill in seeds without a distilled run.
    teacher_preds = {int(s): _predictions(Path(p)) for s, p in vit["runs"].items()}
    for _, r in df[(df.teacher == "ViT") & ~df.sweep & (df.fraction == 1.0)].iterrows():
        teacher_preds[int(r.seed)] = _predictions(runs_dir / Path(r.teacher_run).name) or teacher_preds.get(int(r.seed))

    def seed_preds(c):
        out = {}
        for _, r in df[df.cond == c].iterrows():
            if r.run in paths and (p := _predictions(paths[r.run])) is not None:
                out[int(r.seed)] = p
        return out

    table, split_rows = [], []
    for student in STUDENTS.values():
        base, kd = seed_preds(cond(student)), seed_preds(cond(student, "ViT"))
        rep = {}
        for name, preds in (("without", base), ("with", kd)):
            rep[name] = {
                s: 100 * repeated_teacher_errors(t[0], teacher_preds[s][1], t[1], teacher_true=teacher_preds[s][0])
                for s, t in preds.items()
                if teacher_preds.get(s)
            }
        if not rep["without"] or not rep["with"]:
            continue
        d = paired_stats(rep["without"], rep["with"])
        table.append(
            (
                student,
                ", ".join(f"{rep['without'][s]:.1f}" for s in sorted(rep["without"])),
                ", ".join(f"{rep['with'][s]:.1f}" for s in sorted(rep["with"])),
                "-"
                if d is None
                else f"{d['mean']:+.1f} ± {d['std']:.1f} pp ({'> 2·SE' if d['significant'] else 'within the noise'})",
            )
        )
        for name, preds in (("without distillation", base), ("with ViT teacher", kd)):
            parts = [errors_inside_outside(t, p, BULLY_BREEDS) for _, (t, p) in sorted(preds.items())]
            split_rows.append(
                (
                    f"{student} {name}",
                    ", ".join(str(i) for i, _ in parts),
                    ", ".join(str(o) for _, o in parts),
                )
            )
    lines += [
        "Share of the ViT teacher's errors that the student repeats with the same wrong breed (%, per seed).",
        "",
        *md_table(["Student", "without distillation", "with ViT teacher", "Change (paired)"], table),
        "",
        "### 7.2 Where does the gain come from? Errors on the bully breeds and on the other 21 breeds (per seed)",
        "",
        *md_table(["Model", "Errors bully breeds", "Errors other breeds"], split_rows),
        "",
        "### 7.3 Confusions among the bully breeds (sum over the seeds, share per true breed in %)",
        "",
    ]
    models = [("ViT teacher", teacher_preds)]
    students = (("without KD", cond("DeiT-S")), ("with KD", cond("DeiT-S", "ViT")))
    models += [(f"DeiT-S {n}", seed_preds(c)) for n, c in students]
    for name, preds in models:
        true = [y for _, (t, _) in sorted(preds.items()) for y in t]
        pred = [y for _, (_, p) in sorted(preds.items()) for y in p]
        if not true:
            continue
        rows = confusion_rows(true, pred, BULLY_BREEDS)
        cols = [*BULLY_BREEDS, "other"]
        lines += [
            f"**{name}**",
            "",
            *md_table(["true \\ predicted", *cols], [(a, *(f"{100 * rows[a][c]:.1f}" for c in cols)) for a in rows]),
            "",
        ]
    lines += ["### 7.4 Calibration: ECE without and with distillation (paired per seed)", ""]
    ece_rows = []
    for student in STUDENTS.values():
        for fam in ("ViT", "CNN"):
            base = df[df.cond == cond(student)].set_index("seed")["ece"].to_dict()
            kd = df[df.cond == cond(student, fam)].set_index("seed")["ece"].to_dict()
            if not base or not kd:
                continue
            d = paired_stats(base, kd)
            if d is None:  # no seed in common
                continue
            ece_rows.append(
                (
                    f"{student} with {fam} teacher",
                    ", ".join(f"{base[s]:.3f}" for s in sorted(base)),
                    ", ".join(f"{kd[s]:.3f}" for s in sorted(kd)),
                    f"{d['mean']:+.4f} ({'> 2·SE' if d['significant'] else 'within the noise'})",
                )
            )
    lines += [*md_table(["Condition", "ECE without KD", "ECE with KD", "Change"], ece_rows), ""]
    return lines


def pairing_warnings(df, teachers: dict) -> list[str]:
    """Distilled runs whose teacher is not the chosen station-1 model of the same seed.

    The report pairs student seed k with teacher seed k; ``make station2`` runs it that way. A run trained
    by hand with another teacher (or the config's fallback teacher) would otherwise be counted silently.
    """
    out = []
    for _, r in df[df.teacher.isin(["ViT", "CNN"])].iterrows():
        info = teachers.get(r.teacher.lower())
        if info is None:
            continue
        if teacher_group(r.teacher_run) != info["group"]:
            out.append(f"`{r.run}`: teacher `{teacher_group(r.teacher_run)}` instead of `{info['group']}`")
        elif teacher_seed(r.teacher_run) != r.seed:
            out.append(f"`{r.run}`: teacher seed {teacher_seed(r.teacher_run)} instead of {r.seed}")
    return out


def _verdict(d) -> str:
    """``"yes"`` / ``"no, the reverse"`` for a significant paired difference, else ``"indistinguishable"``."""
    if not d or d["n"] < 2 or not d["significant"]:
        return f"indistinguishable (difference {100 * d['mean']:+.2f} pp, within the noise)" if d else "open"
    return "yes" if d["mean"] > 0 else "no, the reverse"


def _effect(d) -> str:
    """'positive' / 'negative' (beyond 2 SE) or 'noise' for a paired difference."""
    if not d or d["n"] < 2 or not d["significant"]:
        return "noise"
    return "positive" if d["mean"] > 0 else "negative"


def interpretation(
    gains, teacher_diff, by_cond, cond, t_acc, t_params, tsum, best_T, t_clear, frac_gain, breed_diff, latency,
    max_epochs,
) -> list[str]:  # fmt: skip
    """Data-driven findings with candidate explanations and sources, as material for the discussion.

    The statements are derived from the numbers; they are hypotheses to check and to argue in the paper,
    not finished text.
    """
    out = [
        "",
        "## 9. Findings and possible explanations (material for the discussion)",
        "",
        "Derived from the results. Every line names the finding, a possible reason with source and what "
        "you should check or justify in the paper. Wording and weighing are your job.",
        "",
    ]
    teacher_txt = "unknown" if is_missing(t_acc) else f"{100 * t_acc:.1f} %"
    epochs_txt = f"at most {max_epochs} epochs with early stopping" if max_epochs else "short runs"
    for (student, fam), d in gains.items():
        eff, pp = _effect(d), 100 * d["mean"] if d else 0.0
        if fam != "ViT":
            continue
        if eff == "positive":
            out.append(
                f"- **{student}: distillation helps (+{pp:.2f} pp, > 2·SE).** Possible explanation: the soft "
                'teacher distributions contain similarities between breeds ("dark knowledge", Hinton et al. 2015) '
                "that hard labels do not have. Check: are the breeds with the largest gain visually similar to "
                "other breeds (confusions in station 1)?"
            )
        elif eff == "negative":
            out.append(
                f"- **{student}: distillation hurts ({pp:.2f} pp).** Possible explanations: the student inherits "
                f"errors of the teacher (teacher accuracy {teacher_txt}); students often match the teacher "
                "distribution poorly (Stanton et al. 2021). Check: accuracy of the teacher, choice of α/T (section 4)."
            )
        else:
            out.append(
                f"- **{student}: no reliable effect ({pp:+.2f} pp, "
                f"{'only 1 seed, spread unknown' if not d or d['n'] < 2 else 'within the noise'}).** "
                "Possible reasons: training too "
                "short (distillation needs long, consistent runs, Beyer et al. 2022); capacity gap "
                f"between teacher and student (Cho & Hariharan 2019); teacher accuracy {teacher_txt}. "
                'Important: "no effect" is a valid result if it is justified.'
            )
    g_ti, g_s = gains.get(("DeiT-Ti", "ViT")), gains.get(("DeiT-S", "ViT"))
    if g_ti and g_s:
        verdict = compare_independent(g_ti, g_s)
        sizes = f"(DeiT-Ti {100 * g_ti['mean']:+.2f} pp, DeiT-S {100 * g_s['mean']:+.2f} pp)"
        if verdict.startswith("indistinguishable"):
            out.append(
                f"- **Student size:** both students gain equally {sizes}. Context: the expected "
                "dependence on the capacity gap (Cho & Hariharan 2019; Mirzadeh et al. 2020) does not show "
                "here; possible reasons: short runs, both students are ImageNet-pretrained."
            )
        else:
            bigger = "DeiT-Ti" if g_ti["mean"] > g_s["mean"] else "DeiT-S"
            out.append(
                f"- **Student size:** the gain is larger for {bigger} {sizes}. Context: small students "
                "often benefit more as long as the capacity gap does not become too large (Cho & Hariharan 2019; "
                "teacher assistant idea, Mirzadeh et al. 2020)."
            )
    pairs = {s: d for s, d in teacher_diff.items() if d}
    if pairs and tsum is not None and {"ViT", "CNN"} <= set(tsum.index):
        verdicts = {s: _verdict(d) for s, d in pairs.items()}
        cnn_better = any(v == "yes" for v in verdicts.values())
        acc_v, acc_c = 100 * tsum.loc["ViT", "accuracy_mean"], 100 * tsum.loc["CNN", "accuracy_mean"]
        detail = "; ".join(f"{s}: {v}" for s, v in verdicts.items())
        if cnn_better:
            out.append(
                f"- **CNN teacher beats ViT teacher** ({detail}), although ViT {acc_v:.1f} % vs. CNN {acc_c:.1f} %: "
                "supports the DeiT claim (Touvron et al. 2021) that a CNN teacher passes its inductive bias "
                "(locality) on to the ViT; its errors also differ from those of the student (complementary knowledge)."
            )
            for s in pairs:
                s_acc = by_cond.loc[cond(s, "CNN"), "accuracy_mean"] if cond(s, "CNN") in by_cond.index else None
                if s_acc is not None and 100 * s_acc > acc_c:
                    out.append(
                        f"- **{s} + KD surpasses its CNN teacher** ({100 * s_acc:.2f} % vs. {acc_c:.2f} %). "
                        "Touvron et al. (2021) observe this too: the student learns from labels *and* teacher and is "
                        "not limited to the teacher accuracy. An interesting point for the discussion."
                    )
        elif any(v.startswith("no, the reverse") for v in verdicts.values()):
            out.append(
                f"- **ViT teacher is better than the CNN teacher** ({detail}; ViT {acc_v:.1f} %, CNN {acc_c:.1f} %): "
                "here the accuracy of the teacher and the same architecture of teacher and student seem to matter more "
                "than the inductive bias. Difference to DeiT: there the student learned from scratch on ImageNet."
            )
        else:
            out.append(
                f"- **CNN and ViT teacher are indistinguishable** ({detail}; teacher accuracy ViT {acc_v:.1f} %, "
                f"CNN {acc_c:.1f} %). The DeiT claim (Touvron et al. 2021) that a CNN teacher passes its "
                "inductive bias on to the ViT cannot be confirmed here. Possible reasons: our students are "
                f"already ImageNet-pretrained (in DeiT they learned from scratch), and {epochs_txt} are short for "
                "distillation (Beyer et al. 2022). An honest null result."
            )
    if best_T is not None and not t_clear:
        out.append(
            f"- **Temperature/α:** the differences in the sweep are smaller than the spread across seeds of DeiT-Ti "
            f"(best T on average: {best_T:g}). Honest statement: on this dataset distillation is robust to "
            "α and T; a recommendation would need several seeds per cell."
        )
    elif best_T is not None:
        if best_T <= 1:
            out.append(
                "- **Temperature:** T = 1 is best, so soft distributions add hardly any information; the "
                "teacher mainly acts like additional (smoothed) labels."
            )
        else:
            out.append(
                f"- **Temperature:** T = {best_T:g} is best: only smoothed distributions make "
                "similarities between breeds visible (Hinton et al. 2015). Limitation: seed 1 only."
            )
    small = min((f for f in frac_gain if f < 100), default=None)
    if small is not None and 100 in frac_gain:
        verdict = compare_independent(frac_gain[small], frac_gain[100])
        if verdict.startswith("indistinguishable"):
            text = (
                "not reliably different. Interpretation: the spread across seeds with little data is large; the "
                "expected effect (the teacher replaces missing data) cannot be shown here, an honest null result."
            )
        elif verdict == "yes":
            text = "larger. Interpretation: the teacher partly replaces missing training data."
        else:
            text = "smaller. Interpretation: with little data the student also lacks the basis to use the soft targets."
        out.append(
            f"- **Amount of data:** gain from KD with {small} % of the images "
            f"{100 * frac_gain[small]['mean']:+.2f} pp, with 100 % {100 * frac_gain[100]['mean']:+.2f} pp. "
            f"With little data the gain is {text}"
        )
    s_kd = cond("DeiT-S", "ViT")
    if not is_missing(t_acc) and not is_missing(t_params) and s_kd in by_cond.index:
        r = by_cond.loc[s_kd]
        out.append(
            f"- **Is the compression worth it?** DeiT-S + KD reaches {100 * r['accuracy_mean'] / t_acc:.0f} % of the "
            f"teacher accuracy with {t_params / r['total_params_mean']:.1f}× fewer parameters. Weigh this against "
            "the latencies in section 6: for which use (e.g. a mobile device) is this enough?"
        )
        s_lat, t_lat = latency.get("DeiT-S"), latency.get("Teacher ViT")
        if s_lat is not None and t_lat is not None and s_lat >= 0.9 * t_lat:
            out.append(
                f"- **Latency hardly drops** (DeiT-S {s_lat:.2f} ms vs. teacher {t_lat:.2f} ms, batch 1), although "
                "GFLOPs drop many times over: at batch 1 on the GPU the overhead per layer dominates, and "
                "DeiT-S has as many blocks (12) as ViT-B. The advantage shows on CPU/mobile devices or "
                "in throughput with large batches; mention it in the paper."
            )
    if breed_diff is not None and len(breed_diff):
        top = ", ".join(breed_diff[breed_diff > 0].tail(3)[::-1].index) or "none"
        low = ", ".join(breed_diff[breed_diff < 0].head(3).index) or "none"
        out.append(
            f"- **Breeds:** KD gains mainly for {top}, losses for {low}. Justify with example images "
            "(similarity to other breeds, image quality, number of training images)."
        )
    out += [
        "",
        "**Questions the discussion should answer:** Why does distillation help here (or not)? Is the "
        "effect larger than the spread across seeds? What does this mean for using small models? Which "
        "limitations does the experiment have (one dataset, short runs, logit distillation only)?",
    ]
    return out


if __name__ == "__main__":
    main()
