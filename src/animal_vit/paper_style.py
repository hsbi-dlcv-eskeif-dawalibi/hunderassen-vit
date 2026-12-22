"""Shared look of the German paper figures (``scripts/paper_figures.py``, ``scripts/paper_figures_ms2.py``).

Figures are drawn at the column width of the CVPR template so that the text is printed at its true size.
"""

from __future__ import annotations

#: Width of one column of the CVPR template in inches (8.4 cm).
COLUMN = 3.35

#: German names of the station-1 methods, in the order of the figures.
METHOD_LABELS = {
    "ms1_vit_b16_head": "ViT Linear Probing",
    "ms1_vit_b16_lora_r4": "ViT LoRA r=4",
    "ms1_vit_b16_lora_r8": "ViT LoRA r=8",
    "ms1_vit_b16_lora_r16": "ViT LoRA r=16",
    "ms1_vit_b16_lora_r8_all": "ViT LoRA r=8 (alle Layer)",
    "ms1_vit_b16": "ViT volles Fine-Tuning",
    "ms1_resnet50": "ResNet-50 (CNN)",
    "ms1_convnext_t": "ConvNeXt-T (CNN)",
}
#: One marker per method, identical in every figure.
METHOD_MARKERS = dict(zip(METHOD_LABELS, ("o", "s", "^", "D", "v", "P", "X", "*")))


def apply_paper_style() -> None:
    """Small fonts for a figure printed at column width (headless matplotlib)."""
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update(
        {
            "font.size": 6.5,
            "axes.titlesize": 7,
            "axes.labelsize": 7,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6,
            "axes.linewidth": 0.6,
            "mathtext.default": "regular",
        }
    )


def comma_axis(ax, axis: str = "y", digits: int = 0) -> None:
    """German decimal comma on the tick labels of ``axis`` (``"x"`` or ``"y"``)."""
    from matplotlib.ticker import FuncFormatter

    fmt = FuncFormatter(lambda v, _: f"{v:.{digits}f}".replace(".", ","))
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)
