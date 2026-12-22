# Technical documentation

Setup, architecture, configuration and usage of the code. The subject background
(research question, experiment plan, methodology) is described in [`CONTEXT.md`](CONTEXT.md).

---

## Contents

1. [Requirements](#1-requirements)
2. [Installation](#2-installation)
3. [Dataset](#3-dataset)
4. [Project structure](#4-project-structure)
5. [Architecture of the package `animal_vit`](#5-architecture-of-the-package-animal_vit)
6. [Configuring experiments](#6-configuring-experiments)
7. [Training](#7-training)
8. [Analyses](#8-analyses)
9. [Output formats](#9-output-formats)
10. [Tests and code quality](#10-tests-and-code-quality)
11. [Environment variables](#11-environment-variables)
12. [Troubleshooting](#12-troubleshooting)

---

## 1. Requirements

| Component | Note |
|---|---|
| Python | ≥ 3.11 |
| GPU | NVIDIA + CUDA recommended (ViT-B/16, batch 32, fp16: about 10 GB VRAM). Apple Silicon (MPS) and CPU are enough for `make debug` and the tests. |
| Git LFS | for the figures and TensorBoard events in the archive |
| Disk space | about 1 GB dataset, about 350 MB per ViT-B run |

## 2. Installation

**RunPod (rented GPU):** separate step-by-step guide in [`RUNPOD.md`](RUNPOD.md)
(`bash scripts/runpod.sh` starts all three stations).

**One command** (own machine, AI cluster or Colab):

```bash
git clone https://github.com/hsbi-dlcv-eskeif-dawalibi/hunderassen-vit.git && cd hunderassen-vit
make setup        # .venv, PyTorch (CUDA if a GPU is present), project, dataset, tests
make station1     # everything for station 1 (resumable), see section 7
```

`scripts/setup.sh` creates `.venv`, installs PyTorch to match the hardware (NVIDIA → CUDA,
macOS → MPS, otherwise CPU) and the project with dev tools, downloads Oxford-IIIT Pet and runs the tests.
The Makefile then uses `.venv/bin/python` automatically.
Without a virtual environment (Colab, conda, cluster module): `NO_VENV=1 make setup`.

**Colab:**

```bash
!git clone https://github.com/hsbi-dlcv-eskeif-dawalibi/hunderassen-vit.git
%cd hunderassen-vit
!NO_VENV=1 make setup
!make station1 SEEDS="1 2 3"
```

Colab can take the GPU away at any time: just start `make station1` again, finished runs
(`runs/<name>/metrics.json` present) are skipped. Best put `runs/` on Google Drive
(`ANIMAL_RUNS_DIR=/content/drive/MyDrive/hunderassen_runs`).

**Manual:**

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision          # pick a matching CUDA wheel if needed, https://pytorch.org
pip install -e ".[dev]"
make data
```

Note: the project needs `transformers` ≥ 5.25 and PyTorch ≥ 2.6. Runs trained with `transformers` 4 still load
(`load_run` translates their weight names). New heads, random weights and LoRA dropout masks use the same
random numbers as with 4.x, so a seed means the same as for the runs in `results/`.

## 3. Dataset

**Oxford-IIIT Pet** is loaded via torchvision, with class labels and trimaps:

```bash
make data            # = python scripts/prepare_data.py  →  data/oxford_pets/
```

| Split | Origin | Size |
|---|---|---|
| `train` | official `trainval` minus validation | about 2,250 |
| `validation` | 10 % per class from `trainval` (stratified, `data.split_seed`) | about 250 |
| `test` | official `test` | about 2,490 |

The project uses only the **25 dog breeds** (`data.species: dogs`, default). The labels are
renumbered to 0–24. Cue-conflict images must be generated with the same selection
(`make_cue_conflict.py --species dogs`), because they store class numbers.

The validation split depends **only** on `data.split_seed`, not on the training seed. All runs
are therefore selected on the same images.

For tests without a download there is the generic folder dataset `data.name: image_folder`
(`<dir>/{train,validation,test}/<class>/`, path via `IMAGE_FOLDER_DIR`).

## 4. Project structure

```
hunderassen-vit/
├── src/animal_vit/          # package (see section 5)
├── scripts/                 # CLI: train, prepare_data, evaluate_variants, make_cue_conflict,
│                            #      evaluate_shape_bias, saliency_maps, benchmark, summarize,
│                            #      data_report, report_ms1, setup.sh
├── configs/                 # debug.yaml, ms1/, why/, extra/
├── docs/
│   ├── CONTEXT.md           # project context
│   ├── TECHNICAL.md         # this document
│   ├── milestones/          # outline and checklist of the submission (MS1)
├── results/                 # committed results (summary.md, figures)
├── tests/                   # pytest (unit + end-to-end with mini models)
├── paper/ms1/               # MS1 paper in the CVPR 2026 template (LaTeX, German), `make paper`
├── data/      (ignored)     # datasets, cue-conflict images
└── runs/      (ignored)     # training runs
```

## 5. Architecture of the package `animal_vit`

```
configs/*.yaml ─► config.ExperimentConfig ─► training.run_experiment
                                                  │
     ┌──────────────┬──────────────┬──────────────┼───────────────┬─────────────────┐
     ▼              ▼              ▼              ▼               ▼                 ▼
  data.*        models.*      components.*    attention.*   ExperimentTrainer   export_evaluation
  (Pets+masks,  (Auto* classes (pos. embedding, (temperature,  (CE + distillation  (metrics.json,
   splits,       for CNN/ViT/   conv stem)       pruning,       + entropy terms)    report, CM, model/)
   transforms)   Swin)                           entropy)

 runs/<name>/ ─► training.load_run ─► variants · style_transfer · saliency · efficiency ─► summarize
```

| Module | Responsibility |
|---|---|
| `paths.py` | repo, data and run paths, environment variables |
| `config.py` | dataclasses: `model`, `modifications`, `distillation`, `data`, `training`; YAML + `--set`; protection against typos |
| `data.py` | Oxford-IIIT Pet / generic folder dataset (tests), stratified split, transforms (`none`/`light`/`strong`), masks, `collate_fn` |
| `models.py` | loading arbitrary HF image classifiers (seeded like `transformers` 4), weight names of 4.x runs, `model_family`, `set_trainable` |
| `lora.py` | **station 1:** LoRA adapters (`apply_lora`), merging after training (`merge_lora`) |
| `reporting.py` | detailed log per run (`README.md`, learning curves, predictions, data counts) |
| `data_quality.py` | data quality check (colour modes, sizes, duplicates, share of the animal) for `scripts/data_report.py` |
| `components.py` | optional (`configs/extra`): position embeddings (`learned`/`none`/`shuffled`), patch embedding (`linear`/`conv_stem`) |
| `attention.py` | attention temperature (via query scaling), head pruning, attention entropy |
| `training.py` | `ExperimentTrainer` (incl. **distillation**, station 2), `run_experiment`, `load_run` |
| `distillation_analysis.py` | **station 2:** paired differences (2 SE rule), inherited teacher errors, bully breeds, confusions |
| `variants.py` | test image variants: foreground, background, mixed_random, grayscale, patch_shuffle |
| `style_transfer.py` | Gatys style transfer (VGG-19) for cue-conflict images, `shape_bias` |
| `saliency.py` | attention rollout, Grad-CAM, `foreground_focus` |
| `efficiency.py` | parameters, FLOPs (`torch.utils.flop_counter`), latency |
| `evaluation.py` | device selection, batch inference, test split of a run |
| `clip_zeroshot.py` | **station 3:** CLIP zero-shot, prompt sets, linear probe, few-shot |
| `why.py`, `explain.py` | additional blocks: ImageNet matching, near duplicates, explanation methods |
| `report_tools.py` | shared report helpers (paired differences, tables, figures) |
| `metrics.py` | accuracy, macro/weighted P/R/F1, cross entropy, prediction entropy, ECE |
| `plotting.py` | confusion matrix |

**Design decisions**
- *One pipeline for all models:* CNNs (ResNet, ConvNeXt) and transformers (ViT, DeiT, Swin) run
  through `AutoModelForImageClassification` and the same `Trainer`, with the same protocol for all.
- *Runs can be restored:* `load_run` rebuilds the architecture including all modifications from
  `config.json` and loads the weights. The analyses therefore only need the run folder.
- *Lazy imports:* configs, metrics and variants can be tested without the GPU stack.
- *Test set exactly once:* selection on `validation`, `test` after training.

## 6. Configuring experiments

```yaml
name: my_experiment               # folder under runs/
output_dir: null                  # default: runs/<name>

model:
  checkpoint: google/vit-base-patch16-224   # any HF image classifier or local path
  attn_implementation: null       # "eager" for attention weights
  hidden_dropout_prob: null

modifications:                    # adaptation (station 1) and optional modifications (configs/extra)
  positional_embedding: learned   # learned | none | shuffled
  patch_embedding: linear         # linear | conv_stem
  attention_temperature: 1.0
  prune_heads_random: 0
  trainable: all                  # all | head | lora | last_n:<k>
  lora:                           # only with trainable: lora (station 1)
    rank: 8                       # rank r of B·A
    alpha: 16.0                   # scaling alpha/r
    dropout: 0.1
    targets: qv                   # qv | all | list of module name suffixes

distillation:                     # station 2
  teacher: null                   # e.g. runs/ms1_vit_b16_lora_r4_s1
  alpha: 0.5                      # L = alpha*CE + (1-alpha)*T^2*KL
  temperature: 4.0

data:
  name: oxford_pets               # oxford_pets | image_folder (tests)
  species: dogs                   # dogs (25 breeds, project) | cats (12) | all (37)
  augmentation: light             # none | light | strong
  val_fraction: 0.1
  split_seed: 0
  max_samples: null               # debug subset
  download: true

training:
  strategy: cosine                # fixed | linear | cosine | constant
  epochs: 10
  learning_rate: 5.0e-5           # write with a decimal point (YAML)
  batch_size: 32
  seed: 123
  early_stopping_patience: 3
  metric_for_best_model: accuracy
  fp16: true
  extra: {weight_decay: 0.05, warmup_ratio: 0.1}   # further TrainingArguments
```

Overrides: `python scripts/train.py configs/ms1/vit_b16.yaml --set training.seed=2 name=ms1_vit_b16_s2`

## 7. Training

```bash
make debug                  # smoke test (64 images/split, 1 epoch)
make station1               # station 1 complete: data, data-report, ms1, ms1-augment, ms1-benchmark,
                            #   report-ms1, summary, paper (finished runs are skipped)
make ms1                    # ViT (linear probing, LoRA r4/r8/r16/all, full), ResNet-50, ConvNeXt-T × 3 seeds
make ms1-vit                # only the ViT adaptation methods
make ms1-augment            # augmentation none / strong on LoRA r=8 (light = main run)
make report-ms1             # results/ms1/REPORT.md, tables.tex, figures
make why                    # why > 90 %?: without pretraining, ImageNet heads, near duplicates, few-shot, remaining error
make explain                # explanation maps: Grad-CAM, occlusion, contrastive maps, head focus, deletion test
make station2               # station 2 complete: best-models, ms2, ms2-cnn-teacher, ms2-kd-sweep, ms2-data,
                            #   ms2-benchmark, report-ms2, paper-ms2
make report-ms2             # results/ms2/REPORT.md, tables.tex, figures
make all                    # everything of milestones 1 and 2: stations 1 and 2, best-models, why, explain, summary, archive
make smoke                  # everything on a tiny subset (1 seed, 1 epoch) -> runs_smoke/ (functional test)
make paper                  # paper station 1 (LaTeX, CVPR template; latexmk or tectonic)
make paper-ms2              # paper station 2 (draws the German figures first)
make tag MS=ms2             # tag the submitted state (git link in the paper)
make extra                  # optional: position embeddings, conv stem, Swin-T (configs/extra)
make ms1 SEEDS="1"          # one seed only
tensorboard --logdir runs   # live curves
```

## 8. Analyses

| Command | Result (per run) |
|---|---|
| `python scripts/evaluate_variants.py runs/ms1_*` | `variants.csv`: accuracy per variant |
| `make cue-conflict` (once) | `data/cue_conflict/*.png` + `index.csv` |
| `python scripts/evaluate_shape_bias.py runs/ms1_*` | `shape_bias.json` |
| `python scripts/saliency_maps.py runs/ms1_vit_b16_s1 --method rollout gradcam` | `saliency.json`, `saliency_<method>.png` |
| `python scripts/benchmark.py runs/*_s1` | `efficiency.json` |
| `make analysis` | all of the above for all runs |
| `make summary` | `results/summary.{csv,md}`: mean ± std per configuration |
| `make pack` | `results_bundle_<date>.tar.gz`: all results without model weights (download from RunPod) |

## 9. Output formats

`runs/<name>/` contains:

| File | Content |
|---|---|
| `config.json`, `class_names.json` | complete configuration and classes (for `load_run`) |
| `model/` | weights (`model.safetensors`) + processor |
| `metrics.json` | test metrics (`accuracy`, `f1_macro`, `ece`, …), best validation metric, parameters |
| `classification_report.csv`, `confusion_matrix.png` | per class |
| `README.md` | one-page summary of the run (setup, cost, best epoch, test metrics, epoch table) |
| `learning_curves.png`, `history.json` | loss and validation accuracy per epoch, complete training log |
| `predictions.csv` | test prediction per image (true, predicted, confidence) |
| `data_stats.json`, `environment.json` | images per split/class; GPU and library versions |
| `tensorboard/`, `checkpoints/` | training history, last/best checkpoint |
| `variants.csv`, `shape_bias.json`, `saliency.json`, `efficiency.json` | analyses |

## 10. Tests and code quality

```bash
make test     # 83 tests, CPU, under a minute, without downloads
make lint     # ruff check + format --check
```

`tests/test_pipeline.py` trains mini ViTs on an artificial dataset and covers the real
code paths: training, saving/loading, distillation, conv stem, position embeddings, temperature,
saliency, variants, FLOPs. Pre-commit checks Ruff, YAML, large files and clears notebook outputs.

## 11. Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `DATA_ROOT` | `data/` | root of all datasets (`oxford_pets/`, `cue_conflict/`) |
| `IMAGE_FOLDER_DIR` | `data/image_folder` | generic folder dataset (tests) |
| `ANIMAL_RUNS_DIR` | `runs/` | output of the runs |
| `HF_HOME` | `~/.cache/huggingface` | cache of the pretrained models |
| `ANIMAL_NUM_WORKERS` | `4` | DataLoader workers (0 in case of problems on macOS, 8 on RunPod) |

## 12. Troubleshooting

| Problem | Solution |
|---|---|
| `git-lfs: command not found` | `brew install git-lfs && git lfs install` |
| `CUDA out of memory` | `--set training.batch_size=16` |
| fp16 error on Mac/CPU | `--set training.fp16=false` |
| `view size is not compatible …` on an Apple GPU | PyTorch MPS bug in the backward pass (full ViT fine-tuning, head pruning). It does not occur on NVIDIA/RunPod. On the Mac, train on the CPU: `--set training.extra.use_cpu=true` (`make smoke` does this automatically) |
| DataLoader hangs on macOS | `--set training.extra.dataloader_num_workers=0` |
| `NotImplementedError: component swaps support ViT/DeiT-style models only` | position/patch modifications only for ViT/DeiT |
| teacher error "different classes" | teacher and student must be trained on the same dataset |
| `KeyError: Unknown config key(s)` | typo in the YAML |
