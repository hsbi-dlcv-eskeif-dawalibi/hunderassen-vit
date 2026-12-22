<div align="center">

<img src="docs/assets/banner.png" alt="Hunderassen-ViT: Vision Transformers on 25 dog breeds" width="100%">

# 🐕 Hunderassen-ViT

**Vision Transformers on 25 dog breeds: adapting and explaining them**

Course project in the module *Deep Learning for Computer Vision* · M.Sc. Computer Science · Hochschule Bielefeld (HSBI) · winter semester 2026/27

[![CI](https://github.com/hsbi-dlcv-eskeif-dawalibi/hunderassen-vit/actions/workflows/ci.yml/badge.svg)](https://github.com/hsbi-dlcv-eskeif-dawalibi/hunderassen-vit/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-4.48%2B-FFD21E)
![Dataset](https://img.shields.io/badge/data-Oxford--IIIT%20Pet%20(25%20dog%20breeds)-6A5ACD)
![License](https://img.shields.io/badge/License-MIT-blue)
![Code style](https://img.shields.io/badge/code%20style-ruff-D7FF64?logo=ruff&logoColor=black)
![Tests](https://img.shields.io/badge/tests-83%20passed-brightgreen?logo=pytest&logoColor=white)
![Seeds](https://img.shields.io/badge/Seeds-3%20per%20configuration-informational)
![Paper](https://img.shields.io/badge/Paper-CVPR%202026%20Template-B31B1B?logo=latex&logoColor=white)
![Git LFS](https://img.shields.io/badge/Figures-Git%20LFS-F64935?logo=git&logoColor=white)

[Highlights](#-highlights) · [Results](#-results-station-1) · [Quick start](#-quick-start) · [Structure](#%EF%B8%8F-structure) · [Documentation](#-documentation) · [Team](#-team) · [Contributing](#-contributing) · [License](#-license) · [Citation](#-citation)

</div>

---

## 💡 What is it about?

How efficiently can a **Vision Transformer** pretrained on ImageNet be adapted to a fine-grained task
with little data? We study this on the **25 dog breeds of
[Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/)** (≈ 2,250 training images, segmentation masks).

**Station 1 "Adaptation"** (tag `ms1`): linear probing · LoRA (rank 4/8/16, query/value vs.
all layers) · full fine-tuning of ViT-B/16, compared with pretrained CNNs (ResNet-50, ConvNeXt-T).
In addition: why are all models above 90 %? (`make why`) and which parts of the image carry the decision?
(`make explain`).

**Station 2 "Compression"** (this state, tag `ms2`): knowledge distillation of the best ViT from station 1 into
DeiT-Ti (5.5 M parameters) and DeiT-S (21.7 M), each against the same student without a teacher; also ViT vs.
CNN teacher, weight and temperature of the distillation, less training data and the costs (`make station2`).
Station 3 will follow in a later state of this repository.

<p align="center">
  <img src="docs/assets/hunderassen-vit-stations.png" alt="Three stations: Adaptation, Compression and Generalization (to follow) on 25 dog breeds" width="100%">
</p>

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
%%{init: {"flowchart": {"curve": "basis"}}}%%
flowchart TB
    D[("Oxford-IIIT Pet · 25 dog breeds")] --> S1["<b>Station 1: Adaptation</b><br/>ViT-B/16: Linear Probing · LoRA r = 4/8/16 · full fine-tuning<br/>CNNs: ResNet-50 · ConvNeXt-T"]
    S1 -- "best ViT and best CNN, chosen on validation only" --> T["Teacher"]
    T --> S2["<b>Station 2: Compression</b><br/>DeiT-Ti (5.5 M) and DeiT-S (21.7 M), each without and with distillation"]
    S2 --> S3["<b>Station 3: Generalization</b> (to follow)"]
    classDef data fill:#4b5563,stroke:#374151,color:#ffffff
    classDef s1 fill:#2a78d6,stroke:#1d5fb0,color:#ffffff
    classDef teacher fill:#eb6834,stroke:#c4511f,color:#ffffff
    classDef s2 fill:#1baf7a,stroke:#138a5f,color:#ffffff
    classDef later fill:#9ca3af,stroke:#6b7280,color:#ffffff,stroke-dasharray:4 3
    classDef loss fill:#1f2937,stroke:#111827,color:#ffffff
    class D data
    class S1 s1
    class T teacher
    class S2 s2
    class S3 later
```

</details>

All models are pretrained, every configuration runs with **3 seeds**, selection happens only on the
validation split, and differences are only interpreted if they are larger than the spread across seeds.

---

## ✨ Highlights

| | |
|:--|:--|
| 🔁 **One command reproduces everything** | `make all` produces runs, reports, tables and figures; interrupted GPU sessions simply resume. `make smoke` checks the whole pipeline in minutes. |
| 📏 **Clean statistics** | 3 seeds per configuration, model selection only on validation, test exactly once. Differences only count if the paired difference exceeds two standard errors. |
| 🧩 **LoRA implemented from scratch** | Our own adapters in [`lora.py`](src/animal_vit/lora.py) (Hu et al. 2022), tested and merged into the weights after training: the same inference cost as the base ViT. |
| 🔍 **Explanations that are checked** | Grad-CAM, occlusion and contrastive maps ("why A and not B?"), evaluated with the deletion test instead of just pretty heatmaps. |
| 🕵️ **Cross-check for leakage** | A near-duplicate search with CLIP between test and training, runs without pretraining and ImageNet heads without training explain the > 90 %. |
| 📝 **Reports write themselves** | `scripts/report_*.py` produce tables, figures and findings directly from the runs, plus the LaTeX tables for the paper. |
| ✅ **Software quality** | 83 tests on the CPU, GitHub Actions on every push, Ruff and pre-commit, docstrings for every public function. |

---

## 📊 Results (station 1)

Test split (2,486 images), mean ± standard deviation over 3 seeds.

| Method | Test accuracy | Trainable parameters |
|:--|--:|--:|
| ViT-B/16 + LoRA r=8 | **96.21 ± 0.24 %** | 0.31 M |
| ViT-B/16 + LoRA r=4 | 96.11 ± 0.21 % | 0.17 M |
| ViT-B/16 linear probing | 96.03 ± 0.12 % | 0.02 M |
| ViT-B/16 full fine-tuning | 95.39 ± 0.39 % | 85.8 M |
| ConvNeXt-T (pretrained) | 94.78 ± 0.46 % | 27.8 M |
| ResNet-50 (pretrained) | 94.22 ± 0.85 % | 23.6 M |

**Key findings**
- A new linear head is enough: with 0.02 % of the parameters, linear probing is as good as LoRA; full
  fine-tuning is slightly worse.
- Why so high? 22 of the 25 breeds are ImageNet classes: the ImageNet heads recognise them at 96–97 %
  **without any training**, while without pretraining ViT and ResNet reach only 11 and 31 % respectively.
- All models rely on the dog's head (saliency about three times as strong as its share of the area).

<p align="center">
  <img src="docs/assets/hunderassen-vit-efficiency.png" alt="Test accuracy vs. trainable parameters" width="60%">
</p>
<p align="center"><sub>Accuracy vs. trainable parameters (log).</sub></p>

<p align="center">
  <img src="docs/assets/hunderassen-vit-gradcam.png" alt="Grad-CAM maps of ViT LoRA r=4, ConvNeXt-T and ResNet-50 for six validation images with the annotated head box" width="100%">
</p>
<p align="center"><sub>Where the models look (Grad-CAM): warm colours = higher contribution within that image, white box = annotated head. Images: <a href="https://www.robots.ox.ac.uk/~vgg/data/pets/">Oxford-IIIT Pet</a>, <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>.</sub></p>

Details with tables, figures and tested hypotheses: [report station 1](results/ms1/REPORT.md) ·
[why > 90 %](results/why/REPORT.md) · [explanations](results/explain/REPORT.md) ·
[data quality](results/data_quality/README.md) · paper (in German): `make paper`.

## 📊 Results (station 2)

Test split, mean ± standard deviation over 3 seeds; teacher: ViT-B/16 with LoRA r=4 (96.11 %).

| Student | Without distillation | With ViT teacher | Parameters |
|:--|--:|--:|--:|
| DeiT-S | 92.73 ± 0.36 % | **93.31 ± 0.19 %** | 21.7 M |
| DeiT-Ti | 90.06 ± 0.59 % | 90.61 ± 1.00 % | 5.5 M |

**Key findings**
- Distillation helps both students consistently, but only a little (≈ +0.6 percentage points, paired by seed).
- DeiT-S keeps 97 % of the teacher's accuracy with 4× fewer parameters; it is faster only at large batch sizes.
- A CNN teacher, the temperature and less training data do not change the gain measurably.
- Half of the gap to the teacher lies in the four bully breeds; distillation does not help there.

This is how the student learns from the teacher (Hinton et al. 2015): the teacher stays frozen; its soft
probabilities also show the student which breeds resemble each other.

<p align="center">
  <img src="docs/assets/hunderassen-vit-distillation.png" alt="Distillation: teacher and student see the same image, the loss mixes cross-entropy and KL divergence" width="100%">
</p>

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
%%{init: {"flowchart": {"curve": "basis"}}}%%
flowchart LR
    X["Dog image"] --> T["Teacher ViT-B/16<br/>(frozen)"]
    X --> S["Student DeiT-Ti / DeiT-S"]
    T -- "Logits / T" --> P["soft targets"]
    S -- "Logits / T" --> KL["KL divergence"]
    P --> KL
    S -- "Logits" --> CE["Cross-Entropy"]
    Y["true breed"] --> CE
    CE -- "α" --> L(["Loss = α·CE + (1−α)·T²·KL"])
    KL -- "1−α" --> L
    classDef data fill:#4b5563,stroke:#374151,color:#ffffff
    classDef s1 fill:#2a78d6,stroke:#1d5fb0,color:#ffffff
    classDef teacher fill:#eb6834,stroke:#c4511f,color:#ffffff
    classDef s2 fill:#1baf7a,stroke:#138a5f,color:#ffffff
    classDef later fill:#9ca3af,stroke:#6b7280,color:#ffffff,stroke-dasharray:4 3
    classDef loss fill:#1f2937,stroke:#111827,color:#ffffff
    class X,Y data
    class T,P teacher
    class S s2
    class KL,CE s1
    class L loss
```

</details>

Details: [report station 2](results/ms2/REPORT.md) · paper (in German): `make paper-ms2`.

---

## 🚀 Quick start

```bash
git clone https://github.com/hsbi-dlcv-eskeif-dawalibi/hunderassen-vit.git && cd hunderassen-vit
make setup        # once: .venv, PyTorch (GPU if available), package, dataset, tests
make smoke        # complete pipeline on a tiny subset (minutes)
make all          # station 1 + 2 + why + explain + reports (GPU, several hours)
```

| Goal | Command |
|:--|:--|
| Station 1 | `make station1` |
| Station 2 | `make station2` |
| Additional analyses | `make why` · `make explain` |
| Build the paper | `make paper` (latexmk or tectonic) |
| Quality | `make test` · `make lint` |
| On a rented GPU | `bash scripts/runpod.sh`, see the [RunPod guide](docs/RUNPOD.md) |
| A single experiment | `python scripts/train.py configs/ms1/vit_b16_lora_r8.yaml --set training.seed=2` |

What the commands produce one after another (each step builds on the results of the previous one):

<p align="center">
  <img src="docs/assets/hunderassen-vit-make-targets.png" alt="Make targets: make data, make station1, make station2, make why and make explain, up to results and paper" width="100%">
</p>

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
%%{init: {"flowchart": {"curve": "basis"}}}%%
flowchart LR
    A["make data<br/>dataset + splits"] --> B["make station1<br/>runs, report, paper"]
    B -- "results/ms1/best_models.json" --> C["make station2<br/>choose teacher, students ± KD,<br/>report, paper"]
    B --> W["make why · make explain<br/>additional analyses"]
    C --> R[("results/ · paper/")]
    W --> R
    classDef data fill:#4b5563,stroke:#374151,color:#ffffff
    classDef s1 fill:#2a78d6,stroke:#1d5fb0,color:#ffffff
    classDef teacher fill:#eb6834,stroke:#c4511f,color:#ffffff
    classDef s2 fill:#1baf7a,stroke:#138a5f,color:#ffffff
    classDef later fill:#9ca3af,stroke:#6b7280,color:#ffffff,stroke-dasharray:4 3
    classDef loss fill:#1f2937,stroke:#111827,color:#ffffff
    class A data
    class B,W s1
    class C s2
    class R loss
```

</details>

Simply restart interrupted runs: finished runs are skipped.

---

## 🐳 Docker

The image contains the CPU environment with code and configurations. From version v1.1.1 on it is published with
every version. Dataset and model weights are downloaded at run time; for GPU runs, `make setup` still applies.

```bash
docker run --rm -it ghcr.io/hsbi-dlcv-eskeif-dawalibi/hunderassen-vit:latest make help
docker run --rm -it -v "$PWD/data:/app/data" -v "$PWD/runs:/app/runs" ghcr.io/hsbi-dlcv-eskeif-dawalibi/hunderassen-vit:latest python scripts/train.py configs/debug.yaml
```

---

## 🗂️ Structure

```
hunderassen-vit/
├── src/animal_vit/   package: data, models, LoRA, training, analyses, metrics
├── scripts/          CLI: train, report_ms1/ms2, select_teacher, why_analysis, explain, benchmark, setup
├── configs/          one YAML per experiment: ms1/ ms2/ why/ extra/
├── results/          reports, figures and tables (images via Git LFS)
├── paper/ms1/        paper station 1 (LaTeX, CVPR template, German)
├── paper/ms2/        paper station 2 (LaTeX, CVPR template, German)
├── tests/            pytest on the CPU, without downloads
└── docs/             context, architecture, technical docs, requirements, outlines, RunPod
```

---

## 📚 Documentation

| Document | Content |
|:--|:--|
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | modules, data flow, pipeline, where to change what |
| [CONTEXT.md](docs/CONTEXT.md) | module, lecture content, research questions, hypotheses, methodology |
| [TECHNICAL.md](docs/TECHNICAL.md) | installation, config schema, CLI, troubleshooting |
| [REQUIREMENTS.md](docs/REQUIREMENTS.md) | module requirement → implementation → result file |
| [milestones/](docs/milestones) | outline and checklist of the submissions |
| [LITERATURE.md](docs/LITERATURE.md) | literature check of the station 2 paper |
| [RUNPOD.md](docs/RUNPOD.md) | all experiments on a rented GPU |
| [AGENTS.md](AGENTS.md) | rules for AI assistants (Claude Code, Codex, Copilot, Cursor) |
| [CONTRIBUTING.md](CONTRIBUTING.md) | way of working, commits, code and experiment rules |

---

## 👥 Team

<table align="center">
  <tr>
    <td align="center"><a href="https://github.com/weski17"><img src="https://github.com/weski17.png" width="90" alt=""><br><b>Wael Eskeif</b></a><br><sub>M.Sc. Computer Science, HSBI</sub></td>
    <td align="center"><a href="https://github.com/Tareq1337"><img src="https://github.com/Tareq1337.png" width="90" alt=""><br><b>Mohammad Tarek Dawalibi</b></a><br><sub>M.Sc. Computer Science, HSBI</sub></td>
  </tr>
</table>

---

## 🤝 Contributing

Contributions follow the rules in [`CONTRIBUTING.md`](CONTRIBUTING.md), in short:

- **Conventional Commits** (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `exp:` …), small and focused.
- Shared code goes to `src/animal_vit/`, experiments as YAML into `configs/`, scripts stay thin CLI wrappers.
- Before every push: `make test` and `make lint` green, new functions with docstring and test.
- Changes reach the default branch through a pull request with a passing `test` check, not by direct push.
- No data, weights or credentials in the repository; numbers in papers and slides only from `results/`.

---

## 📄 License

- **Code:** [MIT](LICENSE) © 2026 Wael Eskeif, Mohammad Tarek Dawalibi
- **Dataset:** Oxford-IIIT Pet (Parkhi et al., CVPR 2012), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The dataset is not part of the repository and is downloaded via `make data`.
- **Pretrained models:** each under the license of its Hugging Face checkpoint.

---

## 📖 Citation

Metadata in [`CITATION.cff`](CITATION.cff) (GitHub shows "Cite this repository" for it). BibTeX:

```bibtex
@software{eskeif_dawalibi_2026_hunderassen_vit,
  author  = {Eskeif, Wael and Dawalibi, Mohammad Tarek},
  title   = {Hunderassen-ViT: adapting Vision Transformers to 25 dog breeds},
  year    = {2026},
  version = {ms2},
  url     = {https://github.com/hsbi-dlcv-eskeif-dawalibi/hunderassen-vit},
  license = {MIT}
}
```

---

## 🙏 Acknowledgements

Prof. Dr.-Ing. Jan Rexilius for the module *Deep Learning for Computer Vision*, the Visual Geometry Group
(Oxford) for Oxford-IIIT Pet and the projects behind **PyTorch**, **Hugging Face Transformers**,
**scikit-learn**, **pytorch-grad-cam** and **Captum**.

<div align="center">
<sub>Hochschule Bielefeld · Campus Minden · Deep Learning for Computer Vision · Prof. Dr.-Ing. Jan Rexilius</sub>
</div>
