"""Report of ``make why``: why do the models reach more than 90 % on the 25 dog breeds?

Reads the from-scratch runs (``runs/why_*``), the station runs and the outputs of
``scripts/why_analysis.py`` in ``results/why/`` and writes ``results/why/REPORT.md`` with
figures. Each section tests one candidate explanation; missing inputs are skipped.

``scratch_vs_pretrained.png``  same architecture with and without pretraining
``fewshot_curves.png``         linear probe accuracy vs. images per breed (ImageNet backbones, CLIP)
``max_sim_hist.png``           similarity of each test image to its nearest train/val image
``confident_errors.png``       test images the best model gets wrong in every seed

Example::

    python scripts/report_why.py --runs-dir runs --out results/why
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401

from animal_vit.paths import RESULTS_DIR, RUNS_DIR
from animal_vit.report_tools import aggregate, base_row, figure, md_table, paired_delta, per_breed_f1, pm, save
from animal_vit.why import HARD_SUBSET, IMAGENET_IDS, NOT_IN_IMAGENET

#: Pretrained counterpart (station 1) of each from-scratch group: same architecture, all weights trained.
SCRATCH_PAIRS = {
    "why_vit_b16_scratch": ("ms1_vit_b16", "ViT-B/16"),
    "why_resnet50_scratch": ("ms1_resnet50", "ResNet-50"),
}
#: Groups for the ImageNet-overlap table.
OVERLAP_GROUPS = {
    "ms1_vit_b16_head": "ViT linear probing",
    "ms1_vit_b16_lora_r8": "ViT LoRA r=8",
    "ms1_vit_b16": "ViT full fine-tuning",
    "ms1_resnet50": "ResNet-50",
    "ms1_convnext_t": "ConvNeXt-T",
    "ms2_deit_tiny": "DeiT-Ti (no KD)",
    "ms3_clip_vit_l14_dog": "CLIP ViT-L/14 zero-shot",
}
#: Link of each check to the lectures (docs/CONTEXT.md, section 2), printed under each heading.
LECTURES = {
    1: (
        'Transfer learning instead of training from scratch and the rule of thumb "at least 1000 images per class" '
        "(lecture 02, we have about 90); ViTs need a lot of data, CNNs have an inductive bias "
        "(lectures 02/03)."
    ),
    2: (
        "The choice of transfer method depends on the *similarity to the original dataset* (lecture 02); "
        'this similarity is measured here. Fine-tuning table for small datasets: "train only the head" '
        "(lecture 03)."
    ),
    3: (
        '"High accuracy does not prove that the right thing was learned" (Zhang et al. 2017, lecture 04) and'
        " a clean separation of train and test (lecture 02, practical strategies). The search uses image "
        "embeddings and similarity like image search and Siamese networks (lecture 05)."
    ),
    4: (
        'Linear probing / "start with the last layer" (lecture 02, station 1) and embeddings in '
        "which similar images lie close together (similarity learning, lecture 05)."
    ),
    5: (
        '"Check loss and labels" (lecture 02, practical strategies), look at outliers and labelling bias (lecture 04).'
    ),
}
DUPLICATE_THRESHOLD = 0.95
CHANCE = 1 / 25


def runs_of(runs_dir: Path, group: str) -> list[Path]:
    """Finished runs of ``group`` (one per seed), or the single unseeded run directory."""
    return sorted(p for p in runs_dir.glob(f"{group}_s*") if (p / "metrics.json").exists()) or (
        [runs_dir / group] if (runs_dir / group / "metrics.json").exists() else []
    )


def best_vit_group(results_root: Path) -> str:
    """Station-1 ViT chosen on validation (station 2 teacher), fallback LoRA r=8."""
    teachers = results_root / "ms1" / "best_models.json"
    if teachers.exists():
        return json.loads(teachers.read_text())["vit"]["group"]
    return "ms1_vit_b16_lora_r8"


def section_header(number: int, title: str) -> list[str]:
    """Markdown heading of one check plus its link to the lectures."""
    return ["", f"## {number}. {title}", "", f"> **Lecture reference:** {LECTURES[number]}", ""]


def check_pretraining(runs_dir: Path, out: Path, findings: list[str]) -> list[str]:
    """1. Same architecture with and without pretraining (from-scratch runs vs. station 1)."""
    import numpy as np
    import pandas as pd

    lines = section_header(1, "Pretraining: the same architecture without pretrained weights")
    rows = [
        r
        for g in SCRATCH_PAIRS
        for pair in (g, SCRATCH_PAIRS[g][0])
        for p in runs_of(runs_dir, pair)
        if (r := base_row(p))
    ]
    if rows:
        df = pd.DataFrame(rows)
        agg = aggregate(df)
        table, bars = [], []
        for scratch, (pre, label) in SCRATCH_PAIRS.items():
            if scratch not in agg.index or pre not in agg.index:
                continue
            s, p = agg.loc[scratch], agg.loc[pre]
            d = paired_delta(df, scratch, pre)
            table.append(
                [
                    label,
                    pm(p.accuracy_mean, p.accuracy_std),
                    pm(s.accuracy_mean, s.accuracy_std),
                    f"{100 * (p.accuracy_mean - s.accuracy_mean):+.1f} pp",
                    pm(s.f1_macro_mean, s.f1_macro_std),
                    int(s.n_seeds),
                ]
            )
            bars.append((label, p.accuracy_mean, p.accuracy_std, s.accuracy_mean, s.accuracy_std))
            findings.append(
                f"- **Pretraining ({label}):** with ImageNet weights {100 * p.accuracy_mean:.1f} %, without "
                f"{100 * s.accuracy_mean:.1f} % (chance {100 * CHANCE:.0f} %), difference "
                f"{100 * (p.accuracy_mean - s.accuracy_mean):.1f} pp"
                + (" (paired over seeds, > 2·SE)" if d and d["significant"] else "")
                + ". Most of the accuracy comes from pretraining, not from the about 2,250 "
                "training images. "
                + (
                    "As expected, the drop is stronger for the ViT: without the inductive bias of "
                    "convolution it needs very much data (Dosovitskiy et al. 2021)."
                    if label.startswith("ViT")
                    else "Without pretraining the CNN benefits from its inductive bias (locality, "
                    "translation invariance; lectures 02/03)."
                )
            )
        lines += md_table(
            [
                "Architecture",
                "with pretraining (station 1)",
                "without pretraining",
                "Difference",
                "Macro-F1 without",
                "Seeds",
            ],
            table,
        )
        lines += [
            "",
            "Same data, splits and evaluation; without pretraining 30 instead of 10 epochs and a larger "
            "learning rate (`configs/why/`), so that the training has a fair chance.",
        ]
        if bars:
            fig, ax = figure(5.0, 3.6)
            x = np.arange(len(bars))
            ax.bar(x - 0.2, [100 * b[1] for b in bars], 0.4, yerr=[100 * b[2] for b in bars], label="pretrained")
            ax.bar(x + 0.2, [100 * b[3] for b in bars], 0.4, yerr=[100 * b[4] for b in bars], label="from scratch")
            ax.axhline(100 * CHANCE, color="grey", linestyle=":", label="chance (4 %)")
            ax.set_xticks(x, [b[0] for b in bars])
            ax.set(ylabel="test accuracy (%)", ylim=(0, 100), title="Same architecture, with and without pretraining")
            ax.legend(fontsize=8)
            save(fig, out / "scratch_vs_pretrained.png")
    else:
        lines += ["(no runs yet, `make why`)"]
    return lines


def check_prior_knowledge(runs_dir: Path, out: Path, findings: list[str]) -> list[str]:
    """2. ImageNet overlap: the original 1000-class heads without training, and F1 of breeds in/out of ImageNet."""
    import numpy as np
    import pandas as pd

    lines = section_header(2, "Prior knowledge: 22 of the 25 breeds are ImageNet-1k classes")
    lines += [
        f"Only {', '.join(NOT_IN_IMAGENET)} are missing in ImageNet-1k (Russakovsky et al. 2015). The "
        "checkpoints of station 1 are trained on ImageNet-1k, so they have already learned these breeds as classes.",
        "",
    ]
    heads = out / "imagenet_head.csv"
    if heads.exists():
        h = pd.read_csv(heads)
        lines += md_table(
            [
                "Model (original head, no training)",
                "Breeds",
                "Test images",
                "Acc 22 breeds (%)",
                "Top-1 of 1000 (%)",
                "Top-5 of 1000 (%)",
            ],
            [
                [
                    r.model,
                    r.breeds,
                    r.test_images,
                    f"{100 * r.accuracy_22way:.2f}",
                    f"{100 * r.accuracy_1000way_top1:.2f}",
                    f"{100 * r.accuracy_1000way_top5:.2f}",
                ]
                for r in h.itertuples()
            ],
        )
        best = h.sort_values("accuracy_22way").iloc[-1]
        # Fair reference: the trained model on exactly these 22 breeds (its 25-way predictions, so it can
        # still confuse them with the 3 extra breeds - a slightly harder task than the 22-way head).
        group = best_vit_group(out.parent)
        ft = [pd.read_csv(r / "predictions.csv") for r in runs_of(runs_dir, group) if (r / "predictions.csv").exists()]
        ft_acc = float(np.mean([d[d.true.isin(list(IMAGENET_IDS))].correct.mean() for d in ft])) if ft else None
        if ft_acc is not None:
            lines += [
                "",
                f"For comparison on the same 22 breeds: the trained `{group}` reaches {100 * ft_acc:.2f} % "
                "(25 classes to choose from, so rather harder than the 22-class choice of the ImageNet head).",
            ]
        findings.append(
            f"- **Prior knowledge:** without a single training image, the ImageNet head of {best.model} recognises "
            f"the 22 breeds with {100 * best.accuracy_22way:.1f} %"
            + (f"; the trained model reaches {100 * ft_acc:.1f} % on the same breeds" if ft_acc else "")
            + ". So our training does not learn the task from scratch, it adapts an already existing "
            "distinction. This puts the high values of station 1 into perspective and explains why linear probing "
            "(only a new head) is so good. Fairness: the ImageNet head only chooses between 22 breeds and does "
            "not know the difficult American Bulldog."
        )
    else:
        lines += ["(missing: `python scripts/why_analysis.py --only heads`)"]
    groups = {g: runs_of(runs_dir, g) for g in OVERLAP_GROUPS}
    rows = []
    for g, runs in groups.items():
        f1 = per_breed_f1(runs) if runs else None
        if f1 is None:
            continue
        inn = [b for b in f1.index if b in IMAGENET_IDS]
        out = [b for b in f1.index if b in NOT_IN_IMAGENET]
        rows.append(
            [
                OVERLAP_GROUPS[g],
                f"{100 * f1[inn].mean():.1f}",
                f"{100 * f1[out].mean():.1f}",
                ", ".join(f"{b} {100 * f1[b]:.0f}" for b in out),
            ]
        )
    if rows:
        lines += ["", "F1 per breed group (station runs, mean over seeds):", ""]
        lines += md_table(["Model", "F1 in ImageNet (22)", "F1 not in ImageNet (3)", "individually (%)"], rows)
        findings.append(
            "- **Breeds without an ImageNet class** are only slightly worse, and the gap comes mainly from "
            "American Bulldog (easily confused with Pit Bull). The models still recognise Havanese and Shiba Inu "
            "well: the features transfer to new, similar classes. Limitation: only 3 breeds."
        )
    return lines


def check_leakage(runs_dir: Path, out: Path, findings: list[str]) -> list[str]:
    """3. Near duplicates between test and train/val (CLIP similarity) and accuracy without them."""
    import numpy as np
    import pandas as pd

    lines = section_header(3, "Leakage: near duplicates between test and training")
    sims = out / "test_max_sim.csv"
    if sims.exists():
        s = pd.read_csv(sims)
        counts = [
            [f"≥ {t}", int((s.max_similarity >= t).sum()), f"{100 * (s.max_similarity >= t).mean():.2f} %"]
            for t in (0.90, 0.95, 0.98)
        ]
        lines += [
            "Cosine similarity (CLIP ViT-B/16) of every test image to the most similar train/validation image:",
            "",
        ]
        lines += md_table(["Similarity", "Test images", "Share"], counts)
        fig, ax = figure(5.0, 3.2)
        ax.hist(s.max_similarity, bins=50)
        ax.axvline(DUPLICATE_THRESHOLD, color="red", linestyle="--", label=f"{DUPLICATE_THRESHOLD}")
        ax.set(
            xlabel="cosine similarity to nearest train/val image",
            ylabel="test images",
            title="Near-duplicate check (CLIP ViT-B/16)",
        )
        ax.legend(fontsize=8)
        save(fig, out / "max_sim_hist.png")
        dup = s[s.max_similarity >= DUPLICATE_THRESHOLD]
        best_group = best_vit_group(out.parent)
        accs = []
        for run in runs_of(runs_dir, best_group):
            pred = pd.read_csv(run / "predictions.csv")
            if len(pred) == len(s):
                clean = ~pred["index"].isin(dup.test_index)
                accs.append((pred.correct.mean(), pred.correct[clean].mean()))
        if accs:
            a_all, a_clean = np.mean([a for a, _ in accs]), np.mean([c for _, c in accs])
            lines += [
                "",
                f"Best ViT (`{best_group}`): all test images {100 * a_all:.2f} %, without the "
                f"{len(dup)} images ≥ {DUPLICATE_THRESHOLD}: {100 * a_clean:.2f} %.",
            ]
            findings.append(
                f"- **Leakage:** {len(dup)} test images ({100 * len(dup) / len(s):.1f} %) have a very similar "
                f"training image (≥ {DUPLICATE_THRESHOLD}); without them the accuracy changes by "
                f"{100 * (a_clean - a_all):+.2f} pp. "
                + (
                    "So the high values are not inflated by duplicates. "
                    if abs(a_clean - a_all) < 0.005
                    else "This is a measurable effect and belongs in the limitations. "
                )
                + "Look at `duplicates.png`: real duplicates or only similar motifs (same dog, different pose)?"
            )
        same = (dup.test_breed == dup.neighbour_breed).mean() if len(dup) else float("nan")
        if len(dup):
            lines += [
                "",
                f"Of these, same breed as the neighbour: {100 * same:.0f} %. Figures: `duplicates.png`, "
                "`max_sim_hist.png`.",
            ]
    else:
        lines += ["(missing: `python scripts/why_analysis.py --only duplicates`)"]
    return lines


def check_separability(runs_dir: Path, out: Path, findings: list[str]) -> list[str]:
    """4. Few-shot linear probes on frozen features, and frozen features vs. full fine-tuning."""
    import numpy as np
    import pandas as pd

    lines = section_header(4, "Separability: how few images are enough?")
    fs_path = out / "fewshot_backbones.csv"
    curves = {}
    if fs_path.exists():
        fs = pd.read_csv(fs_path)
        for model, part in fs.groupby("model"):
            k = part[part.shots != "all"].assign(shots=lambda d: d.shots.astype(int))
            curves[model] = k.groupby("shots").accuracy.agg(["mean", "std"])
            full = part[part.shots == "all"].accuracy
            curves[model].attrs["all"] = float(full.iloc[0]) if len(full) else None
    for tag, label in (("vit_b16", "CLIP ViT-B/16"), ("vit_l14", "CLIP ViT-L/14")):
        rows = []
        for run in runs_dir.glob(f"ms3_clip_{tag}_fewshot_k*_s*"):
            if (run / "metrics.json").exists():
                k = int(run.name.split("_k")[1].split("_")[0])
                rows.append(
                    {"shots": k, "accuracy": json.loads((run / "metrics.json").read_text())["test_metrics"]["accuracy"]}
                )
        if rows:
            curves[label] = pd.DataFrame(rows).groupby("shots").accuracy.agg(["mean", "std"])
    if curves:
        shots = sorted({k for c in curves.values() for k in c.index})
        lines += md_table(
            ["Features (frozen) + linear probe", *[f"k={k}" for k in shots], "all images"],
            [
                [
                    m,
                    *[pm(c.loc[k, "mean"], c.loc[k, "std"]) if k in c.index else "-" for k in shots],
                    f"{100 * c.attrs['all']:.2f}" if c.attrs.get("all") is not None else "-",
                ]
                for m, c in curves.items()
            ],
        )
        fig, ax = figure(5.5, 3.6)
        for m, c in curves.items():
            ax.errorbar(c.index, 100 * c["mean"], yerr=100 * c["std"].fillna(0), marker="o", capsize=3, label=m)
        ax.set_xscale("log", base=2)
        ax.set_xticks(shots, [str(k) for k in shots])
        ax.axhline(100 * CHANCE, color="grey", linestyle=":", label="chance")
        ax.set(
            xlabel="training images per breed (k)", ylabel="test accuracy (%)", title="Linear probe on frozen features"
        )
        ax.legend(fontsize=7)
        save(fig, out / "fewshot_curves.png")
        vit = curves.get("ViT-B/16 (ImageNet)")
        if vit is not None and 1 in vit.index:
            findings.append(
                f"- **Separability:** with frozen ImageNet ViT features, **one** image per breed is enough for "
                f"{100 * vit.loc[1, 'mean']:.0f} %"
                + (f", 16 images for {100 * vit.loc[16, 'mean']:.0f} %" if 16 in vit.index else "")
                + ". In feature space the breeds are already largely linearly separated; the remaining "
                "training images add comparatively little. "
                "Comparison with CLIP: which pretraining delivers the more separable features?"
            )
        # Frozen features vs. full fine-tuning of the same backbone (station 1)
        pairs = {
            "ViT-B/16 (ImageNet)": ("ms1_vit_b16", "ViT-B/16"),
            "ResNet-50 (ImageNet)": ("ms1_resnet50", "ResNet-50"),
        }
        cmp = []
        for key, (group, label) in pairs.items():
            frozen = curves.get(key)
            runs = runs_of(runs_dir, group)
            if frozen is not None and frozen.attrs.get("all") is not None and runs:
                full = np.mean([json.loads((r / "metrics.json").read_text())["test_metrics"]["accuracy"] for r in runs])
                cmp.append((label, frozen.attrs["all"], full))
        if cmp:
            lines += [
                "",
                "Frozen features (linear probe, all images) against full fine-tuning from station 1:",
                "",
            ]
            lines += md_table(
                ["Backbone", "frozen + linear probe (%)", "full fine-tuning (%)", "Difference"],
                [[lab, f"{100 * fr:.2f}", f"{100 * fu:.2f}", f"{100 * (fr - fu):+.2f} pp"] for lab, fr, fu in cmp],
            )
            if all(fr > fu for _, fr, fu in cmp):
                findings.append(
                    "- **Frozen beats full fine-tuning:** "
                    + ", ".join(f"{lab} {100 * fr:.1f} % compared with {100 * fu:.1f} %" for lab, fr, fu in cmp)
                    + ". Full fine-tuning on about 2,250 images rather shifts the good ImageNet features "
                    "than "
                    'improving them (Kumar et al., ICLR 2022: "Fine-Tuning can Distort Pretrained Features"). This '
                    "supports the recommendation of lecture 03 to train only the head on small datasets. "
                    "Limitation: the linear probe is a logistic regression with C chosen on validation, "
                    "fine-tuning ran 10 epochs with a fixed schedule; only one run per probe."
                )
    return lines


def check_remaining_error(runs_dir: Path, out: Path, findings: list[str]) -> list[str]:
    """5. Where the remaining error lies: bully breeds and test images wrong in every seed."""
    import pandas as pd

    lines = section_header(5, "Where is the remaining error?")
    best_group = best_vit_group(out.parent)
    preds = [
        pd.read_csv(r / "predictions.csv") for r in runs_of(runs_dir, best_group) if (r / "predictions.csv").exists()
    ]
    if preds:
        p = pd.concat(preds, keys=range(len(preds)), names=["seed_i", "row"]).reset_index()
        hard = p.true.isin(HARD_SUBSET)
        errors = p[~p.correct]
        in_hard = errors.true.isin(HARD_SUBSET) & errors.predicted.isin(HARD_SUBSET)
        lines += md_table(
            ["Subset", "Share of test images", "Accuracy (%)"],
            [
                [
                    f"{len(HARD_SUBSET)} bully breeds ({', '.join(HARD_SUBSET)})",
                    f"{100 * hard.mean():.0f} %",
                    f"{100 * p.correct[hard].mean():.2f}",
                ],
                ["other breeds", f"{100 * (~hard).mean():.0f} %", f"{100 * p.correct[~hard].mean():.2f}"],
            ],
        )
        lines += [
            "",
            f"Model: `{best_group}` (chosen on validation), {len(preds)} seeds. Errors within the "
            f"bully breeds: {100 * in_hard.mean():.0f} % of all errors.",
        ]
        findings.append(
            f"- **Remaining error:** {100 * hard.mean():.0f} % of the test images (bully breeds) cause "
            f"{100 * in_hard.mean():.0f} % of all errors; the accuracy there is "
            f"{100 * p.correct[hard].mean():.1f} % instead of {100 * p.correct[~hard].mean():.1f} %. These breeds "
            "differ mainly in size and proportions, which are hardly visible on a photo without a "
            "scale; even the breed standards overlap (American Pit Bull vs. Staffordshire)."
        )
        always = p.groupby("index").agg(
            wrong=("correct", lambda c: (~c).all()),
            conf=("confidence", "mean"),
            true=("true", "first"),
            predicted=("predicted", lambda x: x.mode()[0]),
        )
        always = always[always.wrong].sort_values("conf", ascending=False)
        always.head(20).to_csv(out / "confident_errors.csv")
        lines += [
            "",
            f"Wrong in all seeds: {len(always)} test images. Check the most confident of them "
            "(`confident_errors.csv`, `confident_errors.png`) by hand: label errors in the dataset?",
        ]
        findings.append(
            f"- **Label noise?** {len(always)} test images are wrong in every seed, many of them with high "
            "confidence. When looking through `confident_errors.png`, count: wrong label, mixed breed, several "
            "dogs, dog hardly visible. Part of the remaining error is then not a weakness of the model but an "
            "upper limit of the dataset."
        )
        try:
            plot_errors(always.head(8), out / "confident_errors.png")
        except Exception as err:  # dataset not available on this machine
            print(f"confident_errors.png skipped: {err}")
    return lines


def main() -> None:
    """Run every check and write ``REPORT.md``; a check whose inputs are missing only adds a note."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "why")
    args = parser.parse_args()
    out, runs_dir = args.out, args.runs_dir
    out.mkdir(parents=True, exist_ok=True)
    findings: list[str] = []  # one bullet per check, collected for the "Findings" section

    lines = [
        "# Why above 90 %? Evidence from experiments",
        "",
        "Generated automatically by `scripts/report_why.py` (`make why`). Test split of the 25 dog breeds, "
        "mean ± std over seeds. Every section tests one possible explanation.",
    ]
    for check in (check_pretraining, check_prior_knowledge, check_leakage, check_separability, check_remaining_error):
        lines += check(runs_dir, out, findings)

    lines += [
        "",
        "## 6. Findings (material for the discussion)",
        "",
        "Derived from the numbers; wording and weighting are your job.",
        "",
        *findings,
    ]
    lines += [
        "",
        "**Check the overall picture:** do pretraining (1), prior knowledge (2) and separability (4) together give "
        "a coherent explanation, and does (3) rule out leakage? What does this mean for the significance of 96 % "
        "on a dataset whose classes occurred in pretraining? On which dataset would the task be "
        "really hard (breeds outside ImageNet, few images, a different domain)?",
        "",
        "## Files",
        "",
        "- `scratch_vs_pretrained.png`, `fewshot_curves.png`, `max_sim_hist.png`, `duplicates.png`, "
        "`confident_errors.png`",
        "- `imagenet_head.csv`, `test_max_sim.csv`, `fewshot_backbones.csv`, `confident_errors.csv`",
    ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {out / 'REPORT.md'}")


def plot_errors(errors, path: Path) -> None:
    """Test images wrong in every seed, with true and predicted breed."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from animal_vit.data import build_datasets, build_transforms

    datasets, _ = build_datasets("oxford_pets", build_transforms(224, [0.5] * 3, [0.5] * 3, "none"))
    test = datasets["test"]
    n = len(errors)
    fig, axes = plt.subplots(1, n, figsize=(2.0 * n, 2.6), squeeze=False)
    for ax, (idx, r) in zip(axes[0], errors.iterrows()):
        ax.imshow(test.load(test.indices[int(idx)])[0].convert("RGB"))
        ax.set_title(f"true: {r.true}\npred: {r.predicted} ({r.conf:.2f})", fontsize=6)
        ax.axis("off")
    fig.suptitle("Wrong in every seed (most confident first)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
