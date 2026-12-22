"""Result figures of the README in the house style -> ``docs/assets/``.

Inputs: ``results/ms1/methods.csv`` (written by ``make report-ms1``) and ``results/explain/head_examples.png``
(written by ``make explain``, stored with Git LFS). No runs, weights or dataset needed.

    python scripts/readme_figures.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from animal_vit.paths import REPO_ROOT, RESULTS_DIR
from animal_vit.readme_figures import plot_efficiency, plot_gradcam_grid


def main() -> None:
    """Write every README figure to ``--out``."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "assets")
    args = parser.parse_args()
    outputs = (
        plot_efficiency(RESULTS_DIR / "ms1" / "methods.csv", args.out / "hunderassen-vit-efficiency.png"),
        plot_gradcam_grid(RESULTS_DIR / "explain" / "head_examples.png", args.out / "hunderassen-vit-gradcam.png"),
    )
    for out in outputs:
        print(f"saved {out}")


if __name__ == "__main__":
    main()
