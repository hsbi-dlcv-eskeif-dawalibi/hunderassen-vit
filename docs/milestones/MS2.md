# Station 2 "Compression" (paper outline)

**Guiding question (slide 19):** How much can a ViT be shrunk with knowledge distillation without losing much
accuracy?
**Title:** *Wie klein kann ein Vision Transformer für Hunderassen werden? Knowledge Distillation in DeiT-Ti und DeiT-S*
(German title of the paper; in English: "How small can a Vision Transformer for dog breeds get? Knowledge
distillation into DeiT-Ti and DeiT-S")
**Format:** CVPR template, at most 6 pages (without references and appendix) · **Language of the paper:** German ·
**Authors:** Wael Eskeif, Mohammad Tarek Dawalibi

> **LaTeX:** [`paper/ms2/`](../../paper/ms2) (in German), build with `make paper-ms2` (draws the German
> figures first with `scripts/paper_figures_ms2.py`). **Run everything:** `make station2`.
> **Numbers** only from `results/ms2/REPORT.md` (or `tables.tex`) and the runs `runs/ms2_*`.

---

## Task according to the module → where in the paper

| Requirement (station 2) | Implementation | Section |
|---|---|---|
| Model from station 1 as teacher | best ViT by **validation**: LoRA r=4 (`results/ms1/best_models.json`); additionally the best CNN (ConvNeXt-T) | 3.2 |
| Considerably smaller ViT as student | DeiT-Ti (5.5 M, 15.5× smaller), DeiT-S (21.7 M, 4× smaller) | 3.2, Tab. 1 |
| Train the student with and without distillation | `configs/ms2/deit_*.yaml` and `deit_*_distilled.yaml`, 3 seeds, paired by seed | 3.3, 4 |
| Compare with station 1 | station 1 methods in Fig. 1, ConvNeXt-T in the cost discussion | 4, 5 |
| Discuss the results | Q1–Q6 with verdict (Tab. 3), per-breed evaluation (Fig. 4, 5) | 5 |

## Research questions (Q1–Q6)

| Question | Hypothesis | Result |
|---|---|---|
| Q1 Does distillation improve the students? | yes, both | confirmed: +0.55 / +0.58 pp, both > 2 SE |
| Q2 Does the gain depend on the student size? | larger for the smaller one | not supported (−0.03 pp) |
| Q3 How close does DeiT-S get to the teacher? | < 3 pp, faster | partly: −2.80 pp, faster only at batch size 32 |
| Q4 Which temperature is best? | T = 4 | not supported (one seed, 0.03 pp ahead of T = 1) |
| Q5 Which teacher is better? | CNN teacher | not supported (−0.08 / +0.32 pp) |
| Q6 Does distillation help more with little data? | yes | not supported (25 %: −0.56 ± 1.47 pp) |

## Experiments

| Command | Runs | Content |
|---|---|---|
| `make ms2` | 12 | DeiT-Ti and DeiT-S, without and with ViT teacher, 3 seeds each |
| `make ms2-cnn-teacher` | 6 | the same students with ConvNeXt-T as teacher |
| `make ms2-kd-sweep` | 8 | α ∈ {0.1, 0.5, 0.9} × T ∈ {1, 4, 8}, DeiT-Ti, seed 1 (the cell α = 0.5, T = 4 is the main run) |
| `make ms2-data` | 12 | DeiT-Ti with 25 / 50 % of the training images, without and with teacher |
| `make ms2-benchmark` | – | parameters, GFLOPs, latency (batch size 1 and 32) |
| `make report-ms2` | – | `results/ms2/REPORT.md` with paired gains, per-image evaluation (§ 7.1–7.4) |

## Checklist before submission

- [x] all 39 runs finished, `results/ms2/REPORT.md` produced
- [x] structure and page count according to slide 16, main text at most 6 pages in the CVPR template
- [x] at least 5 scientific references, dataset as a reference, prior work named
- [x] teacher chosen on validation only, all numbers as mean ± std over 3 seeds
- [x] the discussion answers "What does this mean?" and relates to the dataset (breeds)
- [x] every figure with axis labels and caption, image credits for photos
- [x] source code documented and tested (`make test`, `make lint`), no models/images in the repo
- [x] git tag `ms2` set, link in the paper
- [ ] AI statement (appendix B) agreed within the team
