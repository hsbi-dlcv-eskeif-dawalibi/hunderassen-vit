# Rules for this repository

These rules apply to all contributions, from humans as well as AI assistants.
Goal: a repository that is runnable, traceable and ready for submission at any time.

---

## 1. Branches

The default branch (currently `meilenstein-2`) is protected: changes go through a **pull request**, and the
`test` check must pass before it can be merged. Direct pushes and force pushes to it are rejected. The default
branch should be runnable at all times: go through the checklist in section 8 before opening a pull request.

Work on a short-lived branch, e.g. `feat/<name>`, `fix/<name>`, `docs/<name>` or `exp/<name>`.

## 2. Commits: Conventional Commits

Format:

```
<type>(<optional scope>): <short description in the imperative>

<optional: why and what, in full sentences>
```

| Type | When |
|---|---|
| `feat` | new function, new experiment, new config |
| `fix` | bug fix (describe **what** was wrong) |
| `docs` | documentation only |
| `refactor` | code restructuring without a change in behaviour |
| `test` | adding or changing tests |
| `style` | formatting, no change in logic |
| `chore` | tooling, dependencies, configuration, cleanup |
| `exp` | adding the results of an experiment to `results/` |

Examples:

```
feat(attention): add real attention-entropy regularisation
fix(cnn): keep a deep copy of the best weights instead of live references
docs: document dataset imbalance in CONTEXT.md
exp(ms1): add LoRA rank ablation results (3 seeds)
```

Rules:
- **One commit = one logical change.** Prefer several small commits.
- Description in English, imperative mood, no trailing period, at most about 72 characters.
- No catch-all commits such as `update`, `fix stuff` or `wip`.

## 3. Code

- **Shared code belongs in `src/animal_vit/`**, not in notebooks or scripts.
  When code is copied for the second time, it belongs in the package.
- **Scripts** in `scripts/` are thin CLI wrappers: parse arguments, call a package function.
- **No hard-coded paths.** Use `animal_vit.paths` (`DATA_DIR`, `RESULTS_DIR`, ...).
- **No magic numbers in notebooks.** Experiment parameters belong in a YAML file under `configs/`.
- **Docstrings** for every module and every public function: what, why, special cases.
  Comments explain the *why*, not the *what*.
- Style: [Ruff](https://docs.astral.sh/ruff/) with line length 120, enforced by pre-commit.
- Type hints for public functions.
- Language in code (names, docstrings, comments) and in documentation: **English**. The papers in `paper/`
  are written in German.

## 4. Experiments

1. **Create a config** under `configs/msN/<name>.yaml` and briefly comment in it what is being tested
   and why.
2. First **`make debug`** or `--set data.max_samples=256`, then the real run.
3. **At least 3 seeds** for every statement that goes into a submission. Report mean ± std.
4. **Model selection only on `validation`.** The test set is evaluated exactly once per final
   configuration and is **never** used for tuning.
5. Always report **accuracy and macro-F1**. The test split is imbalanced.
6. Evaluate runs with the report targets (`make report-ms1`, `make why`, `make explain`) and summarise
   them with `make summary`. Commit reports, tables and figures in `results/` (images via
   Git LFS). **No checkpoints, no `runs/`.**
7. Transfer numbers into the milestone outline (`docs/milestones/`) and into the slides.

## 5. What does not belong in the repository

- Datasets (`data/`), model weights (`*.pt`, `*.pth`, `*.safetensors`), `runs/`
- `.ipynb_checkpoints/`, `__pycache__/`, IDE folders
- Credentials, tokens, `kaggle.json`
- Notebook outputs (removed by `nbstripout`)
- Files > 2 MB without a good reason (figures go through Git LFS)

## 6. Notebooks

- New notebooks only for **exploration and visualisation**. They import from `animal_vit` and
  contain no training logic of their own.
- Naming: `msN_<topic>.ipynb`.

## 7. Sources and academic integrity

The module rules (lecture 01, slide 13) apply:
- **Do not use or share code of other groups.**
- **Attribute external sources**, i.e. papers, websites, books and code snippets, in the code
  (comment with a link) and in presentations.
- The Git history is **not rewritten** (no `push --force` on the default branch, no removal of other people's
  commits). Who contributed what remains traceable.

## 8. Checklist before opening a pull request

- [ ] `make test` is green
- [ ] `make lint` is green
- [ ] new functions have docstrings
- [ ] new experiments have a commented config
- [ ] `docs/CONTEXT.md`, `docs/TECHNICAL.md` or `docs/milestones/` are updated if necessary
- [ ] no data, weights or secrets in the diff
