"""Result figures of the README in the house style -> ``docs/assets/``.

Input: ``results/ms1/methods.csv`` (written by ``make report-ms1``). No runs, weights or dataset needed.

    python scripts/readme_figures.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from animal_vit.paths import REPO_ROOT, RESULTS_DIR
from animal_vit.readme_figures import plot_efficiency


def main() -> None:
    """Write every README figure to ``--out``."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "assets")
    args = parser.parse_args()
    out = plot_efficiency(RESULTS_DIR / "ms1" / "methods.csv", args.out / "hunderassen-vit-effizienz.png")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
