from animal_vit.paper_style import METHOD_LABELS
from animal_vit.paths import RESULTS_DIR
from animal_vit.readme_figures import plot_efficiency


def test_efficiency_figure_from_committed_results(tmp_path):
    methods = RESULTS_DIR / "ms1" / "methods.csv"
    out = plot_efficiency(methods, tmp_path / "effizienz.png")
    assert out.read_bytes().startswith(b"\x89PNG")
    assert len(METHOD_LABELS) == 8
