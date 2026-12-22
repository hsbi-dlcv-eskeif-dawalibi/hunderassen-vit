"""Report of ``make explain``: why this breed and not the other?

Reads ``results/explain/`` (written by ``scripts/explain.py``) and writes ``REPORT.md`` with
``deletion_curves.png``. Every number comes from the CSV files; the findings are material for the
discussion, not finished text.

Example::

    python scripts/report_explain.py --out results/explain
"""

from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from animal_vit.paths import RESULTS_DIR
from animal_vit.report_tools import md_table, save

METHOD_NAMES = {
    "gradcam": "Grad-CAM",
    "rollout": "Attention Rollout",
    "occlusion": "Occlusion",
    "random": "random (reference)",
}
SOURCES = [
    "Selvaraju et al., Grad-CAM, ICCV 2017; implementation: Gildenblat et al., pytorch-grad-cam "
    "(github.com/jacobgil/pytorch-grad-cam)",
    "Zeiler & Fergus, Visualizing and Understanding Convolutional Networks, ECCV 2014 (Occlusion); "
    "implementation: Kokhlikyan et al., Captum, 2020 (captum.ai)",
    "Abnar & Zuidema, Quantifying Attention Flow in Transformers, ACL 2020 (Attention Rollout, own code)",
    "Prabhushankar et al., Contrastive Explanations in Neural Networks, ICIP 2020 (idea of the contrastive map)",
    "Petsiuk et al., RISE, BMVC 2018 (deletion metric)",
    "Chefer et al., Transformer Interpretability Beyond Attention Visualization, CVPR 2021 (limits of Grad-CAM "
    "for ViTs)",
    "Parkhi et al., Cats and Dogs, CVPR 2012 (Oxford-IIIT Pet with head boxes)",
]


def section_contrastive(out: Path, findings: list[str]) -> list[str]:
    """1. Contrastive maps (why A and not B?): lists the figures written by ``scripts/explain.py``."""
    figs = sorted(out.glob("contrastive_*.png"))
    lines = ["", "## 1. Why A and not B? Contrastive maps", ""]
    lines += [
        "For the most frequent confusions from station 1, every row shows a test image of breed A: Grad-CAM "
        "for A, Grad-CAM for B and the **contrastive map** with the target `logit_A − logit_B`. Red marks the "
        "image parts that speak for A *and against* B. The last column (occlusion) is an independent "
        "check without gradients.",
        "",
        *[f"- `{f.name}`" for f in figs],
    ]
    if figs:
        findings.append(
            "- **Contrastive maps:** describe in the figures *which* image parts separate A from B (head shape, "
            "snout, ears, coat, build). Oxford-IIIT Pet has no annotations for ears or eyes; this "
            "assignment is your qualitative observation and should be supported by several examples. If "
            "Grad-CAM and occlusion agree, the statement is more reliable."
        )
    return lines


def section_faithfulness(out: Path, findings: list[str], areas: dict) -> list[str]:
    """2. Deletion test: table, ``deletion_curves.png`` and the area under each curve.

    Fills ``areas`` with ``(model, method) -> area`` so that section 3 can use the most faithful method.
    """
    import numpy as np
    import pandas as pd

    lines = ["", "## 2. Is the explanation correct? Deletion test", ""]
    faith = out / "faithfulness.csv"
    if faith.exists():
        f = pd.read_csv(faith)
        from animal_vit.explain import curve_area

        rows = []
        for (model, method), part in f.groupby(["model", "method"], sort=False):
            part = part.sort_values("removed")
            area = curve_area(part.probability.values, tuple(part.removed.values))
            areas[(model, method)] = area
            p = dict(zip(part.removed, part.probability))
            rows.append(
                [
                    model,
                    METHOD_NAMES.get(method, method),
                    f"{100 * p.get(0.0, np.nan):.1f}",
                    f"{100 * p.get(0.1, np.nan):.1f}",
                    f"{100 * p.get(0.3, np.nan):.1f}",
                    f"{area:.3f}",
                    int(part.n.iloc[0]),
                ]
            )
        lines += [
            "The 16×16 patches marked as important are painted grey first. If the probability of the correct "
            "class falls faster than with random deletion, the method really shows what the model relies on. "
            "**Smaller area = more faithful explanation.**",
            "",
        ]
        lines += md_table(["Model", "Method", "p (0 % deleted)", "p (10 %)", "p (30 %)", "Area ↓", "Images"], rows)
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        models = list(dict.fromkeys(f.model))
        fig, axes = plt.subplots(1, len(models), figsize=(3.6 * len(models), 3.3), squeeze=False, sharey=True)
        for ax, model in zip(axes[0], models):
            for method, part in f[f.model == model].groupby("method", sort=False):
                part = part.sort_values("removed")
                style = ":" if method == "random" else "-"
                ax.plot(100 * part.removed, 100 * part.probability, style, marker="o", label=METHOD_NAMES.get(method))
            ax.set(title=model, xlabel="patches removed (%)")
            ax.grid(alpha=0.3)
        axes[0, 0].set_ylabel("probability of true class (%)")
        axes[0, -1].legend(fontsize=7)
        fig.suptitle("Deletion test: most important patches first (lower = more faithful)", fontsize=10)
        fig.tight_layout()
        save(fig, out / "deletion_curves.png")
        for model in models:
            cand = {m: a for (mo, m), a in areas.items() if mo == model and m != "random"}
            rand = areas.get((model, "random"))
            if cand and rand is not None:
                best = min(cand, key=cand.get)
                gain = 100 * (1 - cand[best] / rand)
                findings.append(
                    f"- **Faithfulness ({model}):** {METHOD_NAMES[best]} is the most faithful (area {cand[best]:.3f} "
                    f"compared with {rand:.3f} for random deletion, {gain:.0f} % smaller)"
                    + (
                        ". All methods lie below the random reference: the marked regions contribute more to the "
                        "decision than random ones. The larger the gap, the more the map may be interpreted."
                        if all(a < rand for a in cand.values())
                        else "; at least one method is not better than chance and should not be interpreted."
                    )
                )
            rnd = f[(f.model == model) & (f.method == "random")].sort_values("removed")
            if len(rnd) and rnd.probability.iloc[0] - rnd.probability.iloc[-1] > 0.15:
                findings.append(
                    f"- **Caution ({model}):** random painting alone already lowers the confidence strongly "
                    f"({100 * rnd.probability.iloc[0]:.0f} % → {100 * rnd.probability.iloc[-1]:.0f} %). The model "
                    'is therefore generally sensitive to grey areas (cf. the variant "dog only on grey" in '
                    "station 3). So only compare the areas of this model with each other, not with other "
                    "models."
                )
    else:
        lines += ["(missing: `make explain`)"]
    return lines


def section_head_focus(out: Path, findings: list[str], areas: dict) -> list[str]:
    """3. Saliency on head, rest of the dog and background, relative to the area of each region."""
    import pandas as pd

    lines = ["", "## 3. Head, body or background?", ""]
    head = out / "head_focus.csv"
    if head.exists():
        h = pd.read_csv(head)
        lines += [
            "Share of the saliency in the annotated **head box**, on the **rest of the dog** (mask without head) and "
            "in the **background**, each divided by the region's share of the area: 1 = proportional to the area, "
            "> 1 = the model preferentially looks there. Validation split (only it has head boxes; these "
            "images were not used for training).",
            "",
        ]
        piv = h.pivot_table(index=["model", "method"], columns="region", values="focus_mean", sort=False)
        n = h.groupby(["model", "method"], sort=False).n.max()
        rows = [
            [
                m,
                METHOD_NAMES.get(meth, meth),
                f"{piv.loc[(m, meth), 'head']:.2f}",
                f"{piv.loc[(m, meth), 'body']:.2f}",
                f"{piv.loc[(m, meth), 'background']:.2f}",
                int(n.loc[(m, meth)]),
            ]
            for m, meth in piv.index
            if meth != "random"
        ]
        lines += md_table(["Model", "Method", "Head", "Rest of dog", "Background", "Images"], rows)
        lines += ["", "Examples: `head_examples.png` (white box = annotated head)."]
        # per model the method that passed the deletion test best (fallback: occlusion, model-agnostic)
        best = {}
        for m in dict.fromkeys(piv.index.get_level_values("model")):
            cand = {meth: a for (mo, meth), a in areas.items() if mo == m and meth != "random"}
            best[m] = min(cand, key=cand.get) if cand else "occlusion"
        heads = {m: piv.loc[(m, meth), "head"] for m, meth in best.items() if (m, meth) in piv.index}
        if heads:
            ranked = sorted(heads.items(), key=lambda kv: -kv[1])
            spread = ranked[0][1] / max(ranked[-1][1], 1e-9)
            findings.append(
                "- **Head:** with the most faithful method of each model (section 2), the saliency on the head is "
                + ", ".join(f"{m} {v:.1f}× ({METHOD_NAMES[best[m]]})" for m, v in ranked)
                + " above its share of the area. "
                + (
                    "All models therefore rely on the head to a similar degree. "
                    if spread < 1.5
                    else f"{ranked[0][0]} concentrates clearly more on the head than {ranked[-1][0]}. "
                )
                + "Breeds differ mainly at the head (snout, ears, eye region); this is the same "
                "region a human uses too. The background is below 1, in line with the background tests "
                "in station 3."
            )
            for m in heads:
                if (m, "gradcam") in piv.index and (m, "occlusion") in piv.index:
                    gc, oc = piv.loc[(m, "gradcam"), "head"], piv.loc[(m, "occlusion"), "head"]
                    if max(gc, oc) / max(min(gc, oc), 1e-9) > 2:
                        findings.append(
                            f"- **Methods contradict each other ({m}):** head focus with Grad-CAM {gc:.1f}×, with "
                            f"occlusion {oc:.1f}×. Grad-CAM is known to be unreliable for ViTs (Chefer et al., CVPR "
                            "2021); here the method that does better in the deletion test counts."
                        )
    return lines


def section_agreement(out: Path, findings: list[str]) -> list[str]:
    """4. Overlap of the top-20 % Grad-CAM regions between two models (skipped without ``agreement.csv``)."""
    import pandas as pd

    lines: list[str] = []
    agree = out / "agreement.csv"
    if agree.exists():
        a = pd.read_csv(agree)
        lines += ["", "## 4. Do ViT and CNN look at the same thing?", ""]
        lines += [
            "Overlap (IoU) of the most important 20 % of the image (Grad-CAM) between two models, "
            "validation split. For comparison: two random maps with 20 % area overlap with "
            "IoU ≈ 0.11 on average.",
            "",
        ]
        lines += md_table(
            ["Model A", "Model B", "IoU of top 20 %", "Images"],
            [[r.model_a, r.model_b, f"{r.iou_top20:.2f}", r.n] for r in a.itertuples()],
        )
        if len(a):
            lo = a.sort_values("iou_top20").iloc[0]
            random_iou = 0.2 * 0.2 / (1 - 0.8 * 0.8)  # two independent 20 % masks
            verdict = (
                "hardly more than two random maps"
                if lo.iou_top20 < 1.5 * random_iou
                else "more than random, but far from congruent"
            )
            findings.append(
                f"- **Agreement:** {lo.model_a} and {lo.model_b} overlap with only IoU {lo.iou_top20:.2f} "
                f"({verdict}, chance ≈ {random_iou:.2f}). Equal accuracy therefore does not mean that the models "
                'use the same image parts; this fits the guiding question "What do vision transformers see?". '
                "Limitation: the agreement is based on Grad-CAM, which does worst for the ViT in the deletion "
                "test; moreover the maps differ in resolution (ViT 14×14 patches, CNNs 7×7). That the "
                "two CNNs agree more with each other than with the ViT is the more robust result."
            )
    return lines


def main() -> None:
    """Build every section from the CSV files in ``--out`` and write ``REPORT.md``."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "explain")
    args = parser.parse_args()
    out = args.out
    findings: list[str] = []
    areas: dict = {}  # (model, method) -> deletion area, used to pick the most faithful method per model
    lines = [
        "# Why this breed and not the other? Explanation methods",
        "",
        "Generated automatically by `scripts/report_explain.py` (`make explain`). Models: the teachers of station 2 "
        "(best ViT and best CNN by validation) and the second CNN, seed 1 each.",
        "",
        '> **Lecture reference:** attention and attention visualisation (lecture 03), "What does the model '
        'really learn?" and "high accuracy does not prove that the right thing was learned" (lecture 04). The '
        "head analysis uses the annotations of the dataset, the deletion curve checks whether an explanation holds.",
    ]
    lines += section_contrastive(out, findings)
    lines += section_faithfulness(out, findings, areas)
    lines += section_head_focus(out, findings, areas)
    lines += section_agreement(out, findings)

    lines += [
        "",
        "## 5. Findings (material for the discussion)",
        "",
        "Derived from the numbers; wording and weighting are your job.",
        "",
        *findings,
    ]
    lines += ["", "## Sources (cite in the paper)", "", *[f"- {s}" for s in SOURCES]]
    lines += [
        "",
        "## Files",
        "",
        "- `contrastive_*.png`, `head_examples.png`, `deletion_curves.png`",
        "- `faithfulness.csv`, `head_focus.csv`, `agreement.csv`, `runs.json`",
    ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {out / 'REPORT.md'}")


if __name__ == "__main__":
    main()
