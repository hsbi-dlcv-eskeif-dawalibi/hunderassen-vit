"""README figures in one house style: cream background, dark olive and brass.

They are drawn from the committed results into ``docs/assets/``. The figures of the submitted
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


#: Panels of ``results/explain/head_examples.png`` as rendered by ``scripts/explain.py``: left and right
#: edge of the six columns, top edge of the three model rows and panel height, in pixels.
GRID_SOURCE_SIZE = (1560, 858)
GRID_COLUMNS = ((20, 257), (276, 514), (533, 770), (790, 1027), (1046, 1284), (1303, 1541))
GRID_ROWS = (72, 335, 598)
GRID_PANEL_HEIGHT = 237
#: Breed of each of the six validation images, as named in ``paper/ms1/sec/5_discussion.tex``.
GRID_BREEDS = (
    "American\nBulldog",
    "Havanese",
    "Saint Bernard",
    "American\nBulldog",
    "English Cocker\nSpaniel",
    "Newfoundland",
)
#: Rows from top to bottom (``results/explain/runs.json``): name, second line, accent colour.
GRID_MODELS = (("ViT", "LoRA r=4", DARK_OLIVE), ("ConvNeXt-T", "CNN", BRASS), ("ResNet-50", "CNN", BRASS))
#: Top left corner of the first panel in the output, and the gap between panels, in pixels.
GRID_ORIGIN = (258, 250)
GRID_GAP = 10


def plot_gradcam_grid(source: Path, out_path: Path) -> Path:
    """Lay out the panels of the Grad-CAM figure of ``make explain`` with title, captions and legend.

    The raw maps and the trained models are not in the repository, so nothing is recomputed: every panel
    (photo, ``jet`` overlay and head box) is copied pixel by pixel from ``source`` without resampling.
    ``source`` is stored with Git LFS.
    """
    import matplotlib
    import numpy as np
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont

    with Image.open(source) as image:
        if image.size != GRID_SOURCE_SIZE:
            raise ValueError(f"{source}: expected a {GRID_SOURCE_SIZE} figure, got {image.size}")
        original = image.convert("RGB")

    def file_of(family: str) -> str:
        return font_manager.findfont(font_manager.FontProperties(family=family))

    body = file_of(_font(("sans.ttf", "DMSans-Regular.ttf"), "DM Sans", "DejaVu Sans"))
    serif = file_of(_font(("editorial.ttf", "CormorantGaramond-Regular.ttf"), "Cormorant Garamond", "DejaVu Serif"))

    left, top = GRID_ORIGIN
    cell = max(x1 - x0 for x0, x1 in GRID_COLUMNS)
    right = left + len(GRID_COLUMNS) * (cell + GRID_GAP) - GRID_GAP
    bottom = top + len(GRID_ROWS) * (GRID_PANEL_HEIGHT + GRID_GAP) - GRID_GAP
    margin = 48
    canvas = Image.new("RGB", (right + margin, bottom + 190), CREAM)
    draw = ImageDraw.Draw(canvas)

    def text(xy, value: str, size: int, colour: str, font: str = body, anchor: str = "ls", width: float = 0):
        """One line of text; the size shrinks until it fits ``width`` (fallback fonts are wider)."""
        face = ImageFont.truetype(font, size)
        while width and face.getlength(value) > width:
            size -= 1
            face = ImageFont.truetype(font, size)
        draw.text(xy, value, font=face, fill=colour, anchor=anchor)
        return face.getlength(value)

    text((margin, 88), "Worauf schauen die Modelle?", 68, DARK_OLIVE, serif)
    subtitle = "Grad-CAM für die annotierte Rasse  ·  sechs Bilder aus dem Validierungssplit  ·  Modelle mit Seed 1"
    text((margin, 134), subtitle, 27, MUTED, width=right - margin)
    draw.rectangle((margin, 158, margin + 96, 161), fill=BRASS)

    for col, ((x0, x1), breed) in enumerate(zip(GRID_COLUMNS, GRID_BREEDS)):
        x = left + col * (cell + GRID_GAP)
        lines = breed.split("\n")
        for i, line in enumerate(reversed(lines)):
            text((x + cell / 2, top - 16 - 28 * i), line, 24, INK, anchor="ms", width=cell)
        for row, y in enumerate(GRID_ROWS):
            panel = original.crop((x0, y, x1, y + GRID_PANEL_HEIGHT))
            canvas.paste(panel, (x, top + row * (GRID_PANEL_HEIGHT + GRID_GAP)))

    for row, (name, detail, accent) in enumerate(GRID_MODELS):
        y = top + row * (GRID_PANEL_HEIGHT + GRID_GAP)
        draw.rectangle((margin, y, margin + 5, y + GRID_PANEL_HEIGHT - 1), fill=accent)
        middle = y + GRID_PANEL_HEIGHT // 2
        text((margin + 24, middle - 4), name, 38, DARK_OLIVE, serif, width=left - margin - 36)
        text((margin + 24, middle + 32), detail, 23, MUTED)

    # Legend: the colour map of the overlay and the meaning of the white box.
    y = bottom + 34
    x = left + text((left, y + 20), "Beitrag im Bild:  gering", 23, INK) + 16
    ramp = matplotlib.colormaps["jet"](np.linspace(0, 1, 260))[:, :3]
    bar = Image.fromarray(np.tile((ramp * 255).astype(np.uint8), (24, 1, 1)))
    canvas.paste(bar, (int(x), y))
    x += bar.width + 16
    x += text((x, y + 20), "hoch", 23, INK) + 64
    draw.rectangle((x, y - 4, x + 32, y + 28), fill=DARK_OLIVE)
    draw.rectangle((x + 6, y + 2, x + 26, y + 22), outline="white", width=2)
    text((x + 46, y + 20), "annotierte Kopf-Box", 23, INK)

    draw.line((margin, bottom + 90, right, bottom + 90), fill=GRID, width=2)
    notes = (
        "Die Farben sind je Bild skaliert und nicht zwischen Bildern vergleichbar. "
        "Beim ViT war Grad-CAM im Deletion-Test die am wenigsten treue Methode.",
        "Bilder: Oxford-IIIT Pet (Parkhi et al., CVPR 2012), CC BY-SA 4.0  ·  "
        "skaliert, zugeschnitten und mit Grad-CAM-Karten überlagert",
    )
    for i, note in enumerate(notes):
        text((margin, bottom + 128 + 34 * i), note, 22, MUTED, width=right - margin)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, optimize=True)
    return out_path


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
