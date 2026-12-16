"""Summarise a learning-rate sweep by *validation* accuracy (model selection never looks at test).

Used by ``make ms1-cnn-lr``: checks on validation which learning rate fits a CNN of station 1 best
(the CNNs first used the ViT rate 5e-5; the sweep chose 2e-4, now set in their configs).

    python scripts/lr_sweep.py runs/lr_resnet50_* [--baseline runs/ms1_resnet50_s*]

Prints mean ± std of the validation accuracy, validation loss and ECE per learning rate and the
best rate. The rate of every run, baseline included, is read from its ``config.json``.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import _bootstrap  # noqa: F401


def best_eval(run: Path) -> dict:
    """Validation metrics of the best checkpoint (by validation accuracy) from ``history.json``."""
    history = json.loads((run / "history.json").read_text())
    evals = [h for h in history if "eval_accuracy" in h]
    return max(evals, key=lambda h: h["eval_accuracy"]) if evals else {}


def learning_rate(run: Path) -> str:
    """Learning rate of a run from its ``config.json``, written like ``2e-4``."""
    lr = float(json.loads((run / "config.json").read_text())["training"]["learning_rate"])
    mantissa, exponent = f"{lr:e}".split("e")
    return f"{float(mantissa):g}e{int(exponent)}"


def main() -> None:
    """Group the runs by learning rate and print the validation table and the best rate."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--baseline", nargs="*", type=Path, default=[], help="runs with the configured rate")
    args = parser.parse_args()

    groups: dict[str, list[dict]] = {}
    for run in [*args.runs, *args.baseline]:
        if (run / "metrics.json").exists():
            groups.setdefault(learning_rate(run), []).append(best_eval(run))
    if not groups:
        raise SystemExit("no finished runs found")

    def stat(rows, key):
        """Mean and std of ``key`` over runs (NaN if no run logged it, std 0 for one run)."""
        vals = [r[key] for r in rows if key in r]
        if not vals:
            return float("nan"), float("nan")
        return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)

    print("| learning rate | seeds | val accuracy (%) | val loss | val ECE |")
    print("|---|---|---|---|---|")
    ranking = []
    for lr in sorted(groups, key=float):
        rows = groups[lr]
        acc, acc_sd = stat(rows, "eval_accuracy")
        loss, loss_sd = stat(rows, "eval_loss")
        ece, _ = stat(rows, "eval_ece")
        ranking.append((acc, -loss, lr))
        print(f"| {lr} | {len(rows)} | {100 * acc:.2f} ± {100 * acc_sd:.2f} | {loss:.3f} ± {loss_sd:.3f} | {ece:.3f} |")
    best = max(ranking)[2]
    print(f"\nbest learning rate on validation: {best} (ties broken by lower validation loss)")


if __name__ == "__main__":
    main()
