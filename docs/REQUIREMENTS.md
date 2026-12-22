# Module requirements → implementation (evidence)

Every requirement from lecture 01 (slides 13, 14, 16, 18–20) and the notes of 15 October 2026, with the
place where it is implemented and the file that holds the result. Everything is produced with **one
command**: `make all` (or `bash scripts/runpod.sh all`).

Legend: ✅ implemented · ⚠️ implemented, decision/justification needed in the paper · 👤 only the team can do it

---

## Station 1 "Adaptation" (30 %)

| Requirement | Status | Implementation | Result |
|---|---|---|---|
| Select a suitable dataset | ✅ | Oxford-IIIT Pet, 25 dog breeds (`data.species: dogs`) | `docs/CONTEXT.md` §4 |
| Check data quality, cleaning, labelling, formatting | ✅ | `make data-report`: images per breed, colour modes, sizes, exact duplicates (also across splits and with different labels), share of the dog; RGB conversion in the loader | `results/data_quality/README.md`, `examples.png` |
| ViT with linear probing (head only) | ✅ | `configs/ms1/vit_b16_head.yaml` | `results/ms1/REPORT.md` |
| ViT with LoRA, different parameters | ✅ | rank 4 / 8 / 16 and query/value vs. all layers (`vit_b16_lora_*.yaml`) | `REPORT.md` §2 |
| Train a CNN | ✅ | ResNet-50, ConvNeXt-T (same protocol) | `REPORT.md`, `efficiency.png` |
| Compare the models | ✅ | table with mean ± std over 3 seeds, accuracy vs. trainable parameters, learning curves, cost | `tables.tex`, `efficiency.png`, `validation_curves.png` |
| Discuss the results | 👤 | the report provides ranking, gaps vs. spread across seeds, error analysis; the team writes the discussion | `REPORT.md`, `per_breed_f1.png`, `confusions.csv` |
| A "somewhat larger model" in station 1 | ✅ | ViT-B/16 (86 M) | – |
| Use augmentation | ✅ | `light` in all runs, comparison none / light / strong (`make ms1-augment`) | `REPORT.md` |

## Station 2 "Compression" (30 %)

| Requirement | Status | Implementation | Result |
|---|---|---|---|
| Model from station 1 as teacher | ✅ | `scripts/select_teacher.py` chooses the best ViT (and the best CNN) by validation only | `results/ms1/best_models.json`, `REPORT.md` §1 |
| Considerably smaller ViT as student | ✅ | DeiT-Ti (5.5 M) and DeiT-S (21.7 M), `configs/ms2/` | `results/ms2/REPORT.md` §2, §6 |
| Student with and without distillation | ✅ | same configs without / with `distillation.teacher`, 3 seeds, paired by seed (`make ms2`) | `REPORT.md` §2–3, `tables.tex` |
| Compare with station 1 | ✅ | station 1 methods in table and figure, ConvNeXt-T as second teacher | `REPORT.md` §2, `paper/ms2` Fig. 1 (in German) |
| Discuss the results | ✅ | Q1–Q6, per-image evaluation: inherited teacher errors, bully breeds, calibration | `REPORT.md` §7–8, `paper/ms2` (in German) |

## Beyond the stations: why above 90 %?

| Question | Status | Implementation | Result |
|---|---|---|---|
| Where do the high values come from? | ✅ | `make why`: without pretraining, ImageNet heads without training, near duplicates, few-shot on frozen features, remaining error; every check with a lecture reference (`docs/CONTEXT.md` §6) | `results/why/REPORT.md`, 5 figures |
| Why this breed and not the other? | ✅ | `make explain`: contrastive Grad-CAM maps, occlusion, attention rollout, head focus, deletion test, ViT/CNN agreement; libraries pytorch-grad-cam and Captum (cited) | `results/explain/REPORT.md` |
| Fair hyperparameters for the CNNs | ✅ | learning rate of ResNet-50 and ConvNeXt-T chosen on validation (`make ms1-cnn-lr`) | `results/ms1/lr_sweep_*.md` |

## Submissions

| Requirement | Status | Implementation |
|---|---|---|
| Station 1: PDF, at most 6 pages, CVPR template | ✅ / 👤 | template `paper/ms1/` (tables/figures automatically), the team writes the text (in German); `make paper` |
| Station 2: PDF, at most 6 pages, CVPR template | ✅ / 👤 | `paper/ms2/` (in German; German figures from `scripts/paper_figures_ms2.py`, table rows from `results/ms2/tables.tex`); `make paper-ms2` |
| Git link | ✅ | tags `ms1` and `ms2`, the link is given in the respective paper; releases with PDF and submission ZIP |
| Structure according to slide 16 (abstract 100–150 words, introduction with contributions, ≥ 5 references, method, results, discussion) | ✅ / 👤 | sections and page budget in `paper/ms1/`, `paper/ms2/` and `docs/milestones/` |
| Literature also on the type of images, dataset as a reference | ✅ | Oxford-IIIT Pet, Stanford Dogs in `main.bib` |
| PDF in German or English | ✅ | both papers in German (babel ngerman, decimal comma) |

## General notes (15 October 2026)

| Note | Status | Implementation |
|---|---|---|
| Source code documented (otherwise no points) | ✅ | docstrings in every module/script, `docs/TECHNICAL.md`, commented configs |
| Do not upload models and images | ✅ | `.gitignore` (`data/`, `runs/`, weights), `make pack` without weights |
| 224 × 224, standard ViT from Hugging Face | ✅ | `google/vit-base-patch16-224` |
| Only one animal species | ✅ | dogs only |
| 5–10 classes recommended | ⚠️ | 25 breeds; justification in the paper (about 200 images per breed, harder fine-grained task). If desired, agree with the lecturer beforehand |
| Results and discussion particularly important | ✅ / 👤 | the reports test hypotheses automatically against the spread across seeds; the team writes the reasoning |
| Resources can be withdrawn | ✅ | all runs resumable (finished ones are skipped) |

## Rules (slide 13)

| Rule | Status | Note |
|---|---|---|
| At most 2 people | ✅ | Wael Eskeif, Mohammad Tarek Dawalibi |
| Attribute external sources | ✅ | sources in docstrings, `docs/CONTEXT.md` §10, `main.bib` |
| Give references | ✅ | bibliographies of both papers, sources in the code and in `docs/` |
| "No code from external sources, e.g. generative AI tools" | ⚠️ 👤 | AI assistance is disclosed in the appendix of both papers (`paper/ms1`, `paper/ms2`); individual commits are not marked. **Clarify with the lecturer before submission** whether and how this is permitted |

---

## What one command produces (`make all`)

```
results/
├── data_quality/      README.md, examples.png, class_counts.png, per_breed.csv
├── ms1/               REPORT.md, tables.tex, efficiency.png, validation_curves.png, per_breed_f1.png, ...
├── ms2/               REPORT.md, tables.tex, runs.csv, 7 figures (distillation)
├── paper/             German paper figures (ms2/ for station 2)
├── why/               REPORT.md, 5 figures, CSV files
├── explain/           REPORT.md, explanation maps, CSV files
└── summary.md         all runs, mean ± std
results_bundle_<date>.tar.gz    everything without model weights (download from RunPod)
```

Afterwards locally: `make paper` and `make paper-ms2` (LaTeX).
