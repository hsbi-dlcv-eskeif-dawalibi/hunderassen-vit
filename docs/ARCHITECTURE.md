# Architecture

How the repository is structured, how the data flows through the pipeline and where to change what.
Setup and config schema are in [`TECHNICAL.md`](TECHNICAL.md), the subject background in
[`CONTEXT.md`](CONTEXT.md).

## 1. Overview

<p align="center">
  <img src="assets/hunderassen-vit-training-pipeline.png" alt="From the config to the paper: configs, train.py, run_experiment, runs, reports, results and papers" width="100%">
</p>

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart LR
    A[configs/<br/>ms1, ms2, why, extra] --> B[scripts/train.py]
    B --> C[src/animal_vit<br/>training.run_experiment]
    C --> D[(runs/&lt;name&gt;_s&lt;seed&gt;/<br/>metrics.json, predictions.csv,<br/>history.json, model/)]
    D -->|teacher, ms2| C
    D --> E[scripts/benchmark.py<br/>evaluate_*.py, saliency_maps.py]
    E --> D
    D --> X[scripts/explain.py]
    D --> R[scripts/report_*.py<br/>select_teacher.py, summarize.py,<br/>paper_figures*.py]
    W[scripts/why_analysis.py<br/>dataset and pretrained backbones only] --> G
    X --> G[(results/<br/>REPORT.md, figures, tables.tex,<br/>best_models.json)]
    G --> X
    R --> G
    G --> R
    G --> H1[paper/ms1<br/>make paper]
    G --> H2[paper/ms2<br/>make paper-ms2]
```

</details>

- **One pipeline for all models.** ViT, ResNet and ConvNeXt run through
  `AutoModelForImageClassification` and the same Hugging Face `Trainer`, with an identical protocol.
- **Runs are the interface.** Every training run writes a folder `runs/<name>_s<seed>/`.
  Trained models are only reached through these folders (`load_run`), never
  through internal state; `why_analysis.py` needs no run, only the dataset and pretrained backbones.
- **Reports produce numbers and text.** `scripts/report_*.py` write `results/<station>/REPORT.md`
  with tables, figures, tested hypotheses and findings. Every section of a report is its own
  function (`section_*` or `check_*`), shared helpers live in `report_tools`. The paper includes
  `results/`.
- **`make` orchestrates everything** and skips finished runs (`scripts/train_if_missing.sh`), so that
  interrupted GPU sessions can simply be restarted.

## 2. Directories

| Folder | Content | Git |
|---|---|---|
| `src/animal_vit/` | Python package: data, models, training, analyses | ✅ |
| `scripts/` | command-line tools (training, evaluation, reports, setup) | ✅ |
| `configs/` | one YAML per experiment: `ms1/`, `ms2/`, `why/`, `extra/`, `debug.yaml` | ✅ |
| `tests/` | pytest, CPU, without downloads (mini ViT from `conftest.py`) | ✅ |
| `results/` | reports, figures, tables per station + `summary.md` | ✅ (images via LFS) |
| `paper/ms1`, `paper/ms2` | papers of station 1 and 2 in the CVPR 2026 template (LaTeX, German) | ✅ |
| `docs/` | context, technical docs, architecture, requirements, outlines, RunPod | ✅ |
| `data/` | Oxford-IIIT Pet (download via `make data`) | ❌ |
| `runs/` | training runs including weights | ❌ |

## 3. Package `animal_vit`

<p align="center">
  <img src="assets/hunderassen-vit-modules.png" alt="Module dependencies in the package animal_vit" width="100%">
</p>

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart TB
    config --> models
    models --> attention
    models --> components
    paths --> data
    attention & components & config & data & lora & metrics --> training
    models & paths & plotting & reporting & seed --> training
    data --> clip_zeroshot & evaluation & style_transfer & variants & why
    models --> saliency
    models & saliency --> explain
    reporting --> report_tools
    report_tools --> distillation_analysis
    report_tools --> reports[scripts/report_*.py]
    paths & paper_style --> readme_figures
    data_quality
    efficiency
```

</details>

| Module | Task | Station |
|---|---|---|
| `paths.py` | all paths (repo, data, runs, results), environment variables | all |
| `config.py` | dataclasses `model`, `modifications`, `distillation`, `data`, `training`; YAML + `--set` | all |
| `data.py` | Oxford-IIIT Pet (25 dog breeds, masks), stratified split, transforms, `collate_fn` | all |
| `models.py` | load Hugging Face classifiers, `model_family`, `set_trainable` | all |
| `lora.py` | insert LoRA adapters and merge them after training | 1 |
| `training.py` | `ExperimentTrainer` (cross entropy, optional distillation from the teacher), `run_experiment`, `load_run` | 1, 2 |
| `distillation_analysis.py` | per-image evaluation: paired differences (2 SE rule), inherited teacher errors, errors on the bully breeds, confusions | 2 |
| `clip_zeroshot.py` | image-text features (CLIP) for the near-duplicate search and few-shot curves | why |
| `variants.py` | test image variants: dog only, background only, foreign background, grayscale, patch shuffle | 3 |
| `efficiency.py` | parameters, GFLOPs, latency (batch 1 and 32) | 1, 2 |
| `why.py` | matching the breeds with ImageNet, neighbour search for near duplicates, frozen features | why |
| `explain.py` | Grad-CAM (pytorch-grad-cam), occlusion (Captum), contrastive maps, head focus, deletion test | explain |
| `saliency.py` | attention rollout, Grad-CAM, foreground focus | explain |
| `metrics.py` | accuracy, macro-F1, cross entropy, ECE | all |
| `reporting.py` | detailed log per run (README, learning curves, predictions) | all |
| `report_tools.py` | paired differences (`paired_delta`), tables, figures, decimal comma | reports |
| `readme_figures.py` | result charts of the README in the house style (`make readme-figures` -> `docs/assets/`), separate from the paper figures | 1 |
| `evaluation.py` | inference helpers of the analysis scripts (device, predictions, test dataset) | all |
| `paper_style.py` | shared look of the German paper figures | 1, 2 |
| `plotting.py` | plotting helpers of the training pipeline | all |
| `seed.py` | reproducibility helpers | all |
| `data_quality.py` | data quality (balance, colour modes, sizes, duplicates, share of the dog) | 1 |
| `components.py`, `attention.py`, `style_transfer.py` | optional analyses (`configs/extra`, `make analysis`) | – |

## 4. Pipeline (milestones 1 and 2)

<p align="center">
  <img src="assets/hunderassen-vit-make-stations.png" alt="The make steps of station 1 and station 2 in detail" width="100%">
</p>

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart TB
    subgraph S1[make station1]
        d[data, data-report] --> m1[ms1] --> aug[ms1-augment] --> b1[ms1-benchmark] --> r1[report-ms1] --> sum[summary] --> p1[paper]
    end
    subgraph S2[make station2]
        best[best-models] --> m2[ms2] --> cnn[ms2-cnn-teacher] --> sweep[ms2-kd-sweep] --> frac[ms2-data] --> b2[ms2-benchmark] --> r2[report-ms2] --> p2[paper-ms2]
    end
    m1 -- station-1 runs --> best
    subgraph S3[Separate targets]
        why[why: in make all]
        explain[explain: in make all]
        lr[ms1-cnn-lr]
        analysis[analysis]
        extra[extra]
    end
```

</details>

`make station1` and `make station2` run the steps of their column from top to bottom. `why` and `explain` are
separate targets (`make all` runs them between the two stations); `ms1-cnn-lr`, `analysis` and `extra` only run
when called. `scripts/select_teacher.py` chooses the best model **by validation accuracy only** (tie →
smaller validation loss); `make best-models` writes the choice to `results/ms1/best_models.json`, which
`explain`, `why` and the station 2 report read. The station 2 training targets pick their teacher by the same
rule (`select_teacher.py --print`). In station 2, student seed *k* learns from the teacher run with seed *k*; all comparisons
with and without distillation are therefore paired by seed.

## 5. One run in detail

1. `scripts/train.py configs/ms1/vit_b16_lora_r4.yaml --set training.seed=2` loads the YAML into
   `ExperimentConfig` (typos in keys lead to an error).
2. `run_experiment` builds the datasets (`data.build_datasets`), the model (`models` + `lora`/`components`),
   optionally the teacher (`load_run`) and the `ExperimentTrainer`.
3. Training with early stopping; the best checkpoint is chosen **on validation**.
4. A single evaluation on `test`: `metrics.json`, `predictions.csv`, `classification_report.csv`,
   confusion matrix, learning curves, `README.md` of the run; LoRA is merged before saving.
5. Later analyses (`evaluate_variants`, `evaluate_shape_bias`, `saliency_maps`, `benchmark`) load the run with
   `load_run` and add files to the same folder (`variants.csv`, `efficiency.json`, ...); `explain` loads runs the
   same way but writes to `results/explain/`.

## 6. Where do I change what?

| I want … | File |
|---|---|
| a new experiment | new YAML in `configs/`, target in the `Makefile` |
| a different model | `model.checkpoint` in the YAML (any HF image classifier) |
| a new adaptation method | `src/animal_vit/` (like `lora.py`) + field in `config.py` + test |
| a new evaluation per run | script in `scripts/`, reads `runs/<name>/` via `load_run` |
| a new statement in the report | the matching `section_*`/`check_*` function in `scripts/report_*.py` (one section = one function), significance via `report_tools.paired_delta` |
| text or numbers in the paper | `paper/ms*/sec/*.tex` (in German); tables come from `results/ms*/tables.tex` |

## 7. Quality

- `make test`: 83 tests on the CPU, including an end-to-end run with a mini ViT and a folder dataset.
- `make lint`: `ruff` (style, imports, bugbear), line length 120.
- GitHub Actions (`.github/workflows/ci.yml`) runs both on every push.
- `make smoke`: the complete pipeline on a tiny subset in minutes.
