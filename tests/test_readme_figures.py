import numpy as np
from PIL import Image

from animal_vit.paper_style import METHOD_LABELS
from animal_vit.paths import RESULTS_DIR
from animal_vit.readme_figures import (
    GRID_COLUMNS,
    GRID_ORIGIN,
    GRID_PANEL_HEIGHT,
    GRID_ROWS,
    GRID_SOURCE_SIZE,
    plot_efficiency,
    plot_gradcam_grid,
)


def test_efficiency_figure_from_committed_results(tmp_path):
    methods = RESULTS_DIR / "ms1" / "methods.csv"
    out = plot_efficiency(methods, tmp_path / "efficiency.png")
    assert out.read_bytes().startswith(b"\x89PNG")
    assert len(METHOD_LABELS) == 8


def test_gradcam_grid_copies_panels_unchanged(tmp_path):
    # Noise instead of the committed figure: CI checks out without Git LFS.
    width, height = GRID_SOURCE_SIZE
    pixels = np.random.default_rng(0).integers(0, 256, (height, width, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(tmp_path / "source.png")

    out = np.asarray(Image.open(plot_gradcam_grid(tmp_path / "source.png", tmp_path / "grid.png")))

    (x0, x1), y0 = GRID_COLUMNS[0], GRID_ROWS[0]
    left, top = GRID_ORIGIN
    panel = out[top : top + GRID_PANEL_HEIGHT, left : left + x1 - x0]
    assert np.array_equal(panel, pixels[y0 : y0 + GRID_PANEL_HEIGHT, x0:x1])
