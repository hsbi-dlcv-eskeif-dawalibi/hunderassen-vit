"""Shared look of the German paper figures (``scripts/paper_figures.py``, ``scripts/paper_figures_ms2.py``).

Figures are drawn at the column width of the CVPR template so that the text is printed at its true size.
"""

from __future__ import annotations

#: Width of one column of the CVPR template in inches (8.4 cm).
COLUMN = 3.35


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
