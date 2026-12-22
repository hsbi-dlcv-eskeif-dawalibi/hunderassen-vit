# AGENTS.md: guide for AI assistants

This file is meant for AI assistants (Claude Code, Codex, Copilot, Cursor …) working in this
repository. Humans find the same in more detail in [`README.md`](README.md) and
[`docs/`](docs).

## The project in one sentence

ViTs and CNNs on the **25 dog breeds of Oxford-IIIT Pet**. This state is **milestone 2**:
station 1 "Adaptation" (linear probing, LoRA, full fine-tuning vs. pretrained CNNs) with the
additional blocks `make why` (why > 90 %?) and `make explain` (explanation maps), and station 2
"Compression" (knowledge distillation of the best ViT into DeiT-Ti and DeiT-S, `make station2`). Station 3
follows in a later state. Module *Deep Learning for Computer Vision*, HSBI, winter semester 2026/27.

## Read before every task

| File | Purpose |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | modules, data flow, pipeline, where to change what |
| [`docs/CONTEXT.md`](docs/CONTEXT.md) | module, lectures, research questions, hypotheses, methodology |
| [`docs/TECHNICAL.md`](docs/TECHNICAL.md) | setup, config schema, CLI, troubleshooting |
| [`docs/REQUIREMENTS.md`](docs/REQUIREMENTS.md) | module requirement → implementation → result file (keep up to date when things change) |
| [`docs/milestones/`](docs/milestones) | outlines and checklists of the submissions |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | binding repository rules |

## Commands

```bash
make setup                 # once: venv, PyTorch, package, dataset, tests
make test                  # pytest on the CPU, without downloads (before every commit)
make lint                  # ruff check + format --check (before every commit)
make smoke                 # whole pipeline on a tiny subset (minutes)
make all                   # station 1 + 2 + why + explain + reports (GPU, several hours)
make station1|why|explain
make paper                 # build the paper (latexmk or tectonic)
python scripts/train.py configs/<...>.yaml --set key=value
```

## Way of working

- Communicate with the team **in German**; write code, docstrings, commit messages and documentation
  **in English**. The papers in `paper/` are written in German.
- **Conventional Commits** (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`, `style:`, `exp:`),
  small and focused.
- The default branch (currently `meilenstein-2`) is protected: work on a branch and open a **pull request**;
  the `test` check must pass before it is merged. No direct pushes.
- Shared code → `src/animal_vit/`, experiments → YAML in `configs/`, CLI → `scripts/`.
  No logic in notebooks. Paths only via `animal_vit.paths`.
- Import heavy dependencies (torch, transformers) **inside** the functions, so that tests and
  helper modules stay lightweight.
- New function → test in `tests/` (without downloads, mini models from `tests/conftest.py`).
- Reports (`scripts/report_*.py`) produce numbers **and** text. Make statements only if the difference
  exceeds the spread across seeds (see `report_tools.paired_delta`, `distillation_analysis.compare_independent`).

## Scientific rules

- Model selection **only on `validation`**, `test` once at the end. Choose hyperparameters (e.g. the CNN
  learning rate) on validation as well.
- 3 seeds, mean ± std, accuracy **and** macro-F1.
- Always adapt CNNs **pretrained** (requirement of the lecturer); training without pretraining only as a
  comparison (`make why`).
- Take numbers in papers, slides and outlines only from `results/`, never invent them.

## Limits

- Do not rewrite the Git history, do not remove commits or author information.
- Do not commit datasets, model weights or credentials (`data/`, `runs/` are ignored).
- Name external sources in the code, in the docs and in the papers (module rule).
- Do not report GPU runs as successful without having seen their output.
- Figures (`*.png`, `*.pdf`) are stored in Git LFS; without `git lfs` they are only placeholder text files.
