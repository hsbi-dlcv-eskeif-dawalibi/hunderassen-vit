"""Station 1 report: everything needed to write the paper, from all ``runs/ms1_*`` directories.

Runs are grouped by name without the seed suffix (``ms1_vit_b16_lora_r8_s2`` -> ``ms1_vit_b16_lora_r8``)
and reported as mean +- standard deviation over the seeds. Output in ``results/ms1/``:

``REPORT.md``                  all tables, rankings and findings in one file (start here)
``methods.csv``                one row per method (means, stds, cost)
``runs.csv``                   one row per run (all seeds)
``tables.tex``                 LaTeX table bodies to paste into ``paper/ms1``
``efficiency.png``             test accuracy vs. trainable parameters (log scale) - "how efficient?"
``validation_curves.png``      validation accuracy per epoch, mean over seeds
``per_breed_f1.png``           macro-F1 per breed of the best method
``confusions.csv``             most frequent confusions of the best method

Example::

    python scripts/report_ms1.py                 # runs/ms1_*_s*
    python scripts/report_ms1.py runs/ms1_*_s*   # explicit
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import _bootstrap  # noqa: F401

from animal_vit.paths import RESULTS_DIR, RUNS_DIR
from animal_vit.report_tools import aggregate as aggregate_groups
from animal_vit.report_tools import decimal_comma, is_missing, load_json, per_breed_f1, validation_curve_rows
from animal_vit.report_tools import group_of as group_of_name

#: Display order and names of the station-1 methods (group name without ``ms1_`` prefix).
METHOD_ORDER = [
    ("vit_b16_head", "ViT linear probing"),
    ("vit_b16_lora_r4", "ViT LoRA r=4"),
    ("vit_b16_lora_r8", "ViT LoRA r=8"),
    ("vit_b16_lora_r16", "ViT LoRA r=16"),
    ("vit_b16_lora_r8_all", "ViT LoRA r=8 (all layers)"),
    ("vit_b16", "ViT full fine-tuning"),
    ("resnet50", "ResNet-50 (CNN)"),
    ("convnext_t", "ConvNeXt-T (CNN)"),
]
LABELS = dict(METHOD_ORDER)


def group_of(run: Path) -> str:
    """Group name: run name without the seed suffix ``_s<k>``."""
    return group_of_name(run.name)


def label_of(group: str) -> str:
    """Readable method name for tables and plots."""
    key = group.removeprefix("ms1_")
    aug = re.search(r"_aug_(none|light|strong)$", key)
    if aug:
        key = key[: aug.start()]
        return f"{LABELS.get(key, key)} [aug {aug.group(1)}]"
    return LABELS.get(key, key)


def read_run(run: Path) -> dict | None:
    """One row per finished run (``metrics.json`` present)."""
    if not (run / "metrics.json").exists():
        return None
    m, cfg = load_json(run / "metrics.json"), load_json(run / "config.json")
    t = m["test_metrics"]
    row = {
        "group": group_of(run),
        "run": run.name,
        "seed": cfg["training"]["seed"],
        "augmentation": cfg["data"]["augmentation"],
        "trainable": cfg["modifications"]["trainable"],
        "accuracy": t["accuracy"],
        "f1_macro": t["f1_macro"],
        "ece": t.get("ece"),
        "val_accuracy": m.get("best_validation_metric"),
        "trainable_params": m.get("trainable_parameters"),
        "total_params": m.get("total_parameters"),
        "train_min": (m.get("train_runtime_s") or 0) / 60 or None,
        "best_epoch": m.get("best_epoch"),
        "epochs_trained": m.get("epochs_trained"),
    }
    if cfg["modifications"]["trainable"] == "lora":
        lora = cfg["modifications"]["lora"]
        row.update(lora_rank=lora["rank"], lora_alpha=lora["alpha"], lora_targets=str(lora["targets"]))
    if (run / "efficiency.json").exists():
        e = load_json(run / "efficiency.json")
        row.update(gflops=e.get("gflops"), latency_ms=e.get("latency_ms_bs1"))
    return row


def aggregate(df):
    """Mean and std per group plus the number of seeds, with readable labels in the display order."""
    out = aggregate_groups(df)
    out["label"] = [label_of(g) for g in out.index]
    order = {f"ms1_{k}": i for i, (k, _) in enumerate(METHOD_ORDER)}
    out["order"] = [order.get(g, 100) for g in out.index]
    return out.sort_values(["order", "label"])


def pm(row, metric: str, scale: float = 100, digits: int = 2) -> str:
    """``mean ± std`` of ``metric`` from an :func:`aggregate` row (``-`` if missing, ``± 0`` for one seed).

    Unlike :func:`animal_vit.report_tools.pm` the spread is always printed, so the tables keep one format.
    """
    mean, std = row.get(f"{metric}_mean"), row.get(f"{metric}_std")
    if is_missing(mean):
        return "-"
    std = 0 if is_missing(std) else std
    return f"{mean * scale:.{digits}f} ± {std * scale:.{digits}f}"


def params_text(row) -> str:
    """Trainable parameters in millions and as share of the model."""
    tr, tot = row.get("trainable_params_mean"), row.get("total_params_mean")
    if is_missing(tr):
        return "-"
    return f"{tr / 1e6:.3f} M ({100 * tr / tot:.2f} %)"


def plot_efficiency(summary, out: Path) -> None:
    """Accuracy vs. trainable parameters: the core figure for 'how efficiently can a ViT be adapted?'."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    # Alternating label offsets: LoRA variants have similar parameter counts and accuracies.
    offsets = [(5, 5), (5, -11), (-5, 9), (5, 14)]
    for i, (_, r) in enumerate(summary.iterrows()):
        if r.get("trainable_params_mean") is None or r["trainable_params_mean"] != r["trainable_params_mean"]:
            continue
        marker = "s" if "CNN" in r["label"] else "o"
        ax.errorbar(
            r["trainable_params_mean"],
            100 * r["accuracy_mean"],
            yerr=100 * (r["accuracy_std"] if r["accuracy_std"] == r["accuracy_std"] else 0),
            fmt=marker,
            capsize=3,
        )
        dx, dy = offsets[i % len(offsets)]
        ax.annotate(r["label"], (r["trainable_params_mean"], 100 * r["accuracy_mean"]), fontsize=7,
                    xytext=(dx, dy), textcoords="offset points", ha="left" if dx > 0 else "right",
                    arrowprops=dict(arrowstyle="-", color="grey", lw=0.5))  # fmt: skip
    ax.set_xscale("log")
    ax.set(
        xlabel="trainable parameters (log scale)", ylabel="test accuracy (%)", title="Accuracy vs. trainable parameters"
    )
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_validation_curves(runs: list[Path], out: Path) -> None:
    """Validation accuracy per epoch, mean over the seeds of each method."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    rows = validation_curve_rows(runs, lambda run: label_of(group_of(run)))
    if not rows:
        return
    df = pd.DataFrame(rows).groupby(["label", "epoch"])["acc"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(6.5, 4))
    # Marker and line style as well as colour: readable in grayscale print and for colour-blind
    # readers (author kit, "Color").
    styles = [(m, ls) for ls in ("-", "--", ":") for m in ("o", "s", "^", "D", "v", "x")]
    for (label, part), (marker, linestyle) in zip(df.groupby("label"), styles):
        ax.plot(part["epoch"], 100 * part["acc"], marker=marker, linestyle=linestyle, markersize=4, label=label)
    ax.set(xlabel="epoch", ylabel="validation accuracy (%)", title="Validation accuracy (mean over seeds)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def per_breed(runs: list[Path]):
    """Mean per-breed F1 over the given runs, hardest breed first (``None`` without reports)."""
    f1 = per_breed_f1(runs)
    return None if f1 is None else f1.sort_values()


def confusions(runs: list[Path], top: int = 10):
    """Most frequent (true -> predicted) errors over the given runs (``predictions.csv``)."""
    import pandas as pd

    frames = [pd.read_csv(run / "predictions.csv") for run in runs if (run / "predictions.csv").exists()]
    if not frames:
        return None
    df = pd.concat(frames)
    wrong = df[~df["correct"]]
    return (
        wrong.groupby(["true", "predicted"]).size().sort_values(ascending=False).head(top).rename("count").reset_index()
    )


#: German method names for the (German) paper table; the markdown report keeps the English labels.
LATEX_LABELS = {
    "ViT linear probing": "ViT Linear Probing",
    "ViT LoRA r=8 (all layers)": "ViT LoRA r=8 (alle Layer)",
    "ViT full fine-tuning": "ViT volles Fine-Tuning",
}


def latex_rows(summary) -> str:
    """Rows for the method table of the paper: method & acc & F1 & trainable & time."""
    lines = ["% Generated by scripts/report_ms1.py - paste into paper/ms1/sec/4_results.tex"]
    best_acc, best_f1 = summary["accuracy_mean"].max(), summary["f1_macro_mean"].max()
    for _, r in summary.iterrows():
        tr = r.get("trainable_params_mean")
        train = "-" if tr != tr or tr is None else f"{tr / 1e6:.2f}\\,M"
        time = r.get("train_min_mean")
        time_text = "-" if time != time or time is None else f"{time:.1f}"
        gf = r.get("gflops_mean")
        gflops = "-" if gf != gf or gf is None else f"{gf:.1f}"
        acc = pm(r, "accuracy").replace("±", "$\\pm$")
        f1 = pm(r, "f1_macro").replace("±", "$\\pm$")
        if r["accuracy_mean"] == best_acc:
            acc = f"\\textbf{{{acc}}}"
        if r["f1_macro_mean"] == best_f1:
            f1 = f"\\textbf{{{f1}}}"
        lines.append(
            f"{LATEX_LABELS.get(r['label'], r['label'])} & "
            + decimal_comma(f"{acc} & {f1} & {train} & {time_text} & {gflops}")
            + " \\\\"
        )
    return "\n".join(lines) + "\n"


def section_methods(main_methods, best_group: str) -> list[str]:
    """1. Main table of the adaptation methods, ranking and gaps to the best ViT relative to the seed spread."""
    lines = [
        "# Station 1 - Results report",
        "",
        "Generated automatically by `scripts/report_ms1.py`. All values: test split, mean ± standard deviation",
        "over the seeds. Selection of the best checkpoint and the best method on validation only.",
        "",
        "## 1. Adaptation methods (core of station 1)",
        "",
        "| Method | Seeds | Test acc (%) | Macro-F1 (%) | Val acc (%) | Trainable parameters "
        "| Training time (min) | Best epoch | ECE |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in main_methods.iterrows():
        lines.append(
            f"| {r['label']} | {r['n_seeds']} | {pm(r, 'accuracy')} | {pm(r, 'f1_macro')} | {pm(r, 'val_accuracy')} | "
            f"{params_text(r)} | {pm(r, 'train_min', 1, 1)} | {pm(r, 'best_epoch', 1, 1)} | {pm(r, 'ece', 1, 3)} |"
        )
    ranked = main_methods.sort_values("accuracy_mean", ascending=False)
    best, worst = ranked.iloc[0], ranked.iloc[-1]
    lines += [
        "",
        "**Ranking by test accuracy:** " + " > ".join(ranked["label"]),
        "",
        f"- Best method: **{best['label']}** ({pm(best, 'accuracy')} %), worst: **{worst['label']}** "
        f"({pm(worst, 'accuracy')} %).",
        f"- Best method on validation (teacher for station 2): **{label_of(best_group)}**.",
    ]
    vit = main_methods[main_methods.index.str.startswith("ms1_vit")]
    if len(vit) > 1:
        lines.append(
            "- Gaps to the best ViT method compared with the spread across seeds (only interpret larger gaps):"
        )
        top = vit.sort_values("accuracy_mean").iloc[-1]
        for _, r in vit.iterrows():
            if r.name == top.name:
                continue
            gap = 100 * (top["accuracy_mean"] - r["accuracy_mean"])
            spread = 100 * max(
                *(x if x == x else 0 for x in (top["accuracy_std"], r["accuracy_std"]))  # NaN with 1 seed
            )
            if min(top["n_seeds"], r["n_seeds"]) < 2:
                verdict = "only 1 seed, spread unknown (repeat with SEEDS='1 2 3')"
            else:
                verdict = "larger than the spread" if gap > 2 * spread else "within the spread"
            lines.append(f"  - {r['label']}: −{gap:.2f} pp (spread ±{spread:.2f}) → {verdict}")
    return lines


def section_lora(main_methods, df) -> list[str]:
    """2. LoRA variants with rank, alpha and target layers (read from the first run of each group)."""
    lines: list[str] = []
    lora = main_methods[main_methods.index.str.contains("lora")]
    if len(lora):
        lines += [
            "",
            "## 2. LoRA with different parameters",
            "",
            "| Variant | Rank | alpha | Target layers | Test acc (%) | Trainable |",
            "|---|---|---|---|---|---|",
        ]
        for g, r in lora.iterrows():
            first = df[df["group"] == g].iloc[0]
            lines.append(
                f"| {r['label']} | {int(first['lora_rank'])} | {first['lora_alpha']:g} | {first['lora_targets']} | "
                f"{pm(r, 'accuracy')} | {params_text(r)} |"
            )
    return lines


def section_augmentation(main_methods, aug_methods) -> list[str]:
    """3. Augmentation presets none / light (main run) / strong of the same method."""
    lines: list[str] = []
    if len(aug_methods):
        lines += [
            "",
            "## 3. Augmentation",
            "",
            "| Run | Test acc (%) | Macro-F1 (%) | Val acc (%) |",
            "|---|---|---|---|",
        ]
        # The main run of the same method uses the default preset "light".
        bases = {re.sub(r"_aug_(none|light|strong)$", "", g) for g in aug_methods.index}
        rows_aug = [
            (f"{main_methods.loc[g, 'label']} [aug light]", main_methods.loc[g])
            for g in bases
            if g in main_methods.index
        ]
        rows_aug += [(r["label"], r) for _, r in aug_methods.iterrows()]
        for label, r in rows_aug:
            lines.append(f"| {label} | {pm(r, 'accuracy')} | {pm(r, 'f1_macro')} | {pm(r, 'val_accuracy')} |")
    return lines


def section_cost(main_methods) -> list[str]:
    """4. Inference cost (only if ``make ms1-benchmark`` wrote ``efficiency.json``)."""
    lines: list[str] = []
    if "gflops_mean" in main_methods.columns:
        lines += ["", "## 4. Inference cost", "", "| Method | GFLOPs | Latency (ms, batch 1) |", "|---|---|---|"]
        for _, r in main_methods.iterrows():
            lines.append(f"| {r['label']} | {pm(r, 'gflops', 1, 2)} | {pm(r, 'latency_ms', 1, 1)} |")
        lines.append("\nLoRA is merged into the weights after training: same inference cost as the base ViT.")
    return lines


def section_errors(best_group: str, f1, conf) -> list[str]:
    """5. Hardest and easiest breeds and the most frequent confusions of the best method."""
    lines: list[str] = []
    lines += ["", f"## 5. Error analysis: {label_of(best_group)}", ""]
    if f1 is not None:
        lines.append("Hardest breeds (F1): " + ", ".join(f"{k} {100 * v:.1f} %" for k, v in f1.head(5).items()))
        lines.append("")
        lines.append("Easiest breeds (F1): " + ", ".join(f"{k} {100 * v:.1f} %" for k, v in f1.tail(5)[::-1].items()))
    if conf is not None and len(conf):
        lines += [
            "",
            "Most frequent confusions (over all seeds):",
            "",
            "| True | Predicted | Count |",
            "|---|---|---|",
        ]
        lines += [f"| {r['true']} | {r['predicted']} | {r['count']} |" for _, r in conf.iterrows()]
    return lines


def plot_per_breed(f1, best_group: str, out: Path) -> None:
    """Horizontal bar chart of the F1 per breed of the best method."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 0.25 * len(f1) + 1))
    ax.barh(f1.index, 100 * f1.values)
    ax.set(xlabel="F1 (%)", title=f"F1 per breed - {label_of(best_group)}")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> None:
    """Read all station-1 runs, write tables and figures, then assemble ``REPORT.md``."""
    import pandas as pd

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "ms1")
    args = parser.parse_args()
    runs = sorted(args.runs or RUNS_DIR.glob("ms1_*_s*"))
    rows = [r for r in (read_run(run) for run in runs) if r]
    if not rows:
        raise SystemExit("no finished ms1 runs found (run `make ms1` first)")
    args.out.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.out / "runs.csv", index=False)
    summary = aggregate(df)
    summary.to_csv(args.out / "methods.csv")
    main_methods = summary[~summary.index.str.contains("_aug_")]
    aug_methods = summary[summary.index.str.contains("_aug_")]

    plot_efficiency(main_methods, args.out / "efficiency.png")
    plot_validation_curves([r for r in runs if "_aug_" not in r.name], args.out / "validation_curves.png")
    (args.out / "tables.tex").write_text(latex_rows(main_methods))

    # The station-2 teacher: the choice of select_teacher.py when it exists (same tie rule), else the ViT
    # method with the best validation accuracy. Chosen on validation, never on test.
    best_file = args.out / "best_models.json"
    if best_file.exists() and "vit" in load_json(best_file):
        best_group = load_json(best_file)["vit"]["group"]
    else:
        vit_methods = main_methods[main_methods.index.str.startswith("ms1_vit")]
        best_group = (vit_methods if len(vit_methods) else main_methods)["val_accuracy_mean"].idxmax()
    best_runs = [r for r in runs if group_of(r) == best_group]
    f1 = per_breed(best_runs)
    conf = confusions(best_runs)
    if conf is not None:
        conf.to_csv(args.out / "confusions.csv", index=False)
    if f1 is not None:
        plot_per_breed(f1, best_group, args.out / "per_breed_f1.png")

    lines = section_methods(main_methods, best_group)
    lines += section_lora(main_methods, df)
    lines += section_augmentation(main_methods, aug_methods)
    lines += section_cost(main_methods)
    lines += section_errors(best_group, f1, conf)
    lines += interpretation(main_methods, aug_methods, conf)
    lines += [
        "",
        "## 6. Files",
        "",
        "- `efficiency.png`: accuracy vs. trainable parameters (core figure)",
        "- `validation_curves.png`: learning curves of all methods",
        "- `per_breed_f1.png`, `confusions.csv`: error analysis",
        "- `tables.tex`: table rows for `paper/ms1/sec/4_results.tex` (German, for the paper)",
        "- `methods.csv`, `runs.csv`: all numbers",
        "- Data quality: `results/data_quality/README.md`; per run: `runs/<name>/README.md`",
    ]
    (args.out / "REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:20]))
    print(f"wrote {args.out}")


def interpretation(main_methods, aug_methods, conf) -> list[str]:
    """Data-driven findings with candidate explanations and sources, as material for the discussion."""

    def acc(g):
        """Mean test accuracy of group ``g`` (``None`` if the group did not run)."""
        return main_methods.loc[g, "accuracy_mean"] if g in main_methods.index else None

    def gap_text(a, b) -> str:
        """``a - b`` in pp, with a verdict against the seed spread (needs >= 2 seeds)."""
        ra, rb = main_methods.loc[a], main_methods.loc[b]
        gap = 100 * (ra["accuracy_mean"] - rb["accuracy_mean"])
        if min(ra["n_seeds"], rb["n_seeds"]) < 2:
            return f"{gap:+.2f} pp (1 seed, spread unknown)"
        spread = 100 * max(x if x == x else 0 for x in (ra["accuracy_std"], rb["accuracy_std"]))
        verdict = "larger than the" if abs(gap) > 2 * spread else "within the"
        return f"{gap:+.2f} pp ({verdict} seed spread)"

    out = [
        "",
        "## 5b. Findings and possible explanations (material for the discussion)",
        "",
        "Derived from the results: finding, possible reason with source, what has to be argued in the paper. "
        "Wording and weighing are your job.",
        "",
    ]
    lora = [g for g in main_methods.index if "lora" in g]
    best_lora = max(lora, key=acc) if lora else None
    head, full = "ms1_vit_b16_head", "ms1_vit_b16"
    if best_lora and head in main_methods.index:
        out.append(
            f"- **LoRA vs. linear probing:** {main_methods.loc[best_lora, 'label']} compared with linear probing "
            f"{gap_text(best_lora, head)}. Possible explanation: linear probing can only reweight the frozen "
            "ImageNet features; LoRA additionally adapts the attention and can work out fine breed "
            "differences (Hu et al. 2022). If the gap is small, the ImageNet features are already good "
            "for dogs (ImageNet contains about 120 dog breeds; cf. Kornblith et al. 2019)."
        )
    if best_lora and full in main_methods.index:
        share = (
            100 * main_methods.loc[best_lora, "trainable_params_mean"] / main_methods.loc[full, "trainable_params_mean"]
        )
        out.append(
            f"- **LoRA vs. full fine-tuning:** {gap_text(best_lora, full)} with {share:.2f} % of the trainable "
            "parameters. Possible explanation: the required adaptation has a low rank (Hu et al. 2022); full "
            "fine-tuning is more likely to overfit on about 2,250 images. "
            "Check the learning curves (validation_curves.png)."
        )
    ranks = [(int(re.search(r"lora_r(\d+)$", g).group(1)), g) for g in lora if re.search(r"lora_r\d+$", g)]
    if len(ranks) > 1:
        ranks.sort()
        trend = " → ".join(f"r={r}: {100 * acc(g):.1f} %" for r, g in ranks)
        out.append(
            f"- **LoRA rank:** {trend}. If the accuracy hardly rises, a small rank is enough (diminishing returns, "
            "hypothesis A3); what matters then is *which* layers are adapted."
        )
    if "ms1_vit_b16_lora_r8_all" in main_methods.index and "ms1_vit_b16_lora_r8" in main_methods.index:
        out.append(
            f"- **Target layers:** all linear layers vs. query/value only (r = 8): "
            f"{gap_text('ms1_vit_b16_lora_r8_all', 'ms1_vit_b16_lora_r8')}. Hu et al. (2022) adapt only "
            "query/value; more layers give more degrees of freedom, but also more parameters."
        )
    vit = [g for g in main_methods.index if g.startswith("ms1_vit")]
    cnn = [g for g in main_methods.index if g in ("ms1_resnet50", "ms1_convnext_t")]
    if vit and cnn:
        bv, bc = max(vit, key=acc), max(cnn, key=acc)
        out.append(
            f"- **ViT vs. CNN:** best ViT ({main_methods.loc[bv, 'label']}) compared with best CNN "
            f"({main_methods.loc[bc, 'label']}) {gap_text(bv, bc)}. For context: different pretraining "
            "(ViT ImageNet-21k, CNNs ImageNet-1k), the inductive bias of CNNs helps with little data "
            "(lecture 03), ConvNeXt adopts design decisions of transformers (Liu et al. 2022)."
        )
    if len(aug_methods):
        rows = {re.search(r"_aug_(none|strong)$", g).group(1): r["accuracy_mean"] for g, r in aug_methods.iterrows()}
        base = next(
            (
                main_methods.loc[re.sub(r"_aug_(none|strong)$", "", g), "accuracy_mean"]
                for g in aug_methods.index
                if re.sub(r"_aug_(none|strong)$", "", g) in main_methods.index
            ),
            None,
        )
        if base is not None and rows:
            order = sorted(
                [("none", rows.get("none")), ("light", base), ("strong", rows.get("strong"))],
                key=lambda kv: -1 if kv[1] is None else kv[1],
                reverse=True,
            )
            out.append(
                "- **Augmentation:** order "
                + " > ".join(f"{k} ({100 * v:.1f} %)" for k, v in order if v is not None)
                + ". Possible explanation: with little data, augmentation acts as regularisation (lecture 01, "
                "Steiner et al. 2022); too strong augmentation changes breed features (coat colour, shape) and "
                'hurts (lecture 02: "avoid too much augmentation").'
            )
    for _, r in main_methods.iterrows():
        ece, epoch = r.get("ece_mean"), r.get("best_epoch_mean")
        if ece is not None and ece == ece and ece > 0.3:  # mean confidence far below accuracy
            out.append(
                f"- **Caution, {r['label']} is poorly calibrated (ECE {ece:.2f}, best epoch {epoch:.1f}).** "
                "If the best epoch is at the end of training and the validation loss is still high "
                "(`runs/<name>/history.json`), the model has not converged: learning rate or number of epochs do "
                "not fit the architecture (CNN head and BatchNorm usually need a higher learning rate than a ViT). "
                "The comparison with the ViT is then unfair; readjust the learning rate on validation "
                "(`make ms1-cnn-lr`) or name it as a limitation."
            )
    if conf is not None and len(conf):
        top = conf.iloc[0]
        out.append(
            f"- **Errors:** most frequent confusion {top['true']} → {top['predicted']} ({top['count']}×). "
            "Justify with example images: visually similar breeds, puppies, unusual perspectives?"
        )
    out += [
        "",
        "**Questions the discussion should answer:** Which method is best and why? Is LoRA worth it compared "
        "with linear probing and full fine-tuning (accuracy per parameter, training time)? Are the "
        "differences larger than the spread across seeds? On which data would a different method win?",
    ]
    return out


if __name__ == "__main__":
    main()
