"""README figures in one house style: cream background, dark olive and brass.

They are drawn from the committed result tables into ``docs/assets/``. The figures of the submitted
papers (``results/paper/``, ``scripts/paper_figures*.py``) keep their own look and are not touched.

The fonts (Cormorant Garamond for titles, DM Sans for labels) are not part of the repository. They are
used if they are installed or if their TTF files are in ``fonts/`` (or in the folder named by
``ANIMAL_VIT_FONT_DIR``); otherwise matplotlib's DejaVu fonts are used.
"""

from __future__ import annotations

import os
from pathlib import Path

from animal_vit.paper_style import METHOD_LABELS, METHOD_MARKERS
from animal_vit.paths import REPO_ROOT

CREAM = "#f6f3e9"
INK = "#29352a"
MUTED = "#586457"
DARK_OLIVE = "#293c2d"
BRASS = "#B8963E"
GRID = "#dcd8c8"

#: Label position per method: offset from the point in points, horizontal and vertical alignment, lines.
#: Set by hand for the station-1 results, so that no label covers a point, an error bar or another label.
_PLACEMENT = {
    "ms1_vit_b16_head": ((-6, -17), "left", "center", "ViT Linear Probing"),
    "ms1_vit_b16_lora_r4": ((-9, 9), "right", "center", "ViT LoRA r=4"),
    "ms1_vit_b16_lora_r8": ((0, 24), "center", "center", "ViT LoRA r=8"),
    "ms1_vit_b16_lora_r16": ((4, 17), "left", "center", "ViT LoRA r=16"),
    "ms1_vit_b16_lora_r8_all": ((10, -2), "left", "center", "ViT LoRA r=8\n(alle Layer)"),
    "ms1_vit_b16": ((0, 40), "center", "center", "ViT volles\nFine-Tuning"),
    "ms1_resnet50": ((-10, 0), "right", "center", "ResNet-50 (CNN)"),
    "ms1_convnext_t": ((10, 0), "left", "center", "ConvNeXt-T\n(CNN)"),
}


def _font(files: tuple[str, ...], family: str, fallback: str) -> str:
    """Family name of a house font if it is available, else ``fallback``."""
    from matplotlib import font_manager

    folder = Path(os.environ.get("ANIMAL_VIT_FONT_DIR", REPO_ROOT / "fonts"))
    for name in files:
        path = folder / name
        if path.is_file():
            font_manager.fontManager.addfont(str(path))
            return font_manager.FontProperties(fname=str(path)).get_name()
    installed = {font.name for font in font_manager.fontManager.ttflist}
    return family if family in installed else fallback


def plot_efficiency(methods_csv: Path, out_path: Path) -> Path:
    """Test accuracy (mean and standard deviation over the seeds) vs. trainable parameters, station 1.

    Every method has its own marker and a label next to the point; the colour only separates ViT and CNN.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.ticker import FuncFormatter

    df = pd.read_csv(methods_csv).set_index("group")
    body = _font(("sans.ttf", "DMSans-Regular.ttf"), "DM Sans", "DejaVu Sans")
    serif = _font(("editorial.ttf", "CormorantGaramond-Regular.ttf"), "Cormorant Garamond", "DejaVu Serif")
    style = {
        "font.family": body,
        "font.size": 10.5,
        "mathtext.default": "regular",
        "figure.facecolor": CREAM,
        "savefig.facecolor": CREAM,
        "axes.facecolor": CREAM,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
    }
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(6, 4.9), layout="constrained")
        for group, label in METHOD_LABELS.items():
            row = df.loc[group]
            x, y = row["trainable_params_mean"], 100 * row["accuracy_mean"]
            color = BRASS if "(CNN)" in label else DARK_OLIVE
            ax.errorbar(
                x, y, yerr=100 * row["accuracy_std"], fmt=METHOD_MARKERS[group], color=color,
                capsize=3, markersize=10 if METHOD_MARKERS[group] == "*" else 7.5, lw=1.3,
                markeredgecolor=CREAM, markeredgewidth=0.6,
            )  # fmt: skip
            offset, ha, va, text = _PLACEMENT[group]
            ax.annotate(text, (x, y), xytext=offset, textcoords="offset points", ha=ha, va=va, linespacing=1.15)
        ax.set_xscale("log")
        ax.set_xlim(8e3, 3e8)
        ax.set_ylim(93.2, 96.85)
        ax.set_xlabel("Trainierbare Parameter (logarithmische Skala)", labelpad=8)
        ax.set_ylabel("Test-Accuracy (%)", labelpad=8)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
        ax.grid(which="major")
        fig.suptitle("Test-Accuracy gegen trainierbare Parameter", fontfamily=serif, fontsize=18, color=DARK_OLIVE)
        ax.set_title("Station 1 · Mittelwert ± Standardabweichung über 3 Seeds", fontsize=9.5, color=MUTED, pad=8)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=220)
        plt.close(fig)
    return out_path
