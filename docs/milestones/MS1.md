# Station 1 "Adaptation" (paper outline)

**Guiding question (slide 14):** How efficiently can a pretrained ViT be adapted to a new task?
**Working title:** *How Efficiently Can a Pretrained ViT Be Adapted? Linear Probing, LoRA and CNNs on 25 Dog Breeds*
**Format:** CVPR template, at most 6 pages (without references and appendix) · **Language:** German or English ·
**Authors:** Wael Eskeif, Mohammad Tarek Dawalibi

> **LaTeX template:** [`paper/ms1/`](../../paper/ms1) (CVPR2026-v1; the paper is written in German), build with `make paper`.
> **Run everything:** `make setup` (once), then `make station1`.
> **Numbers** only from `results/ms1/REPORT.md` (or `tables.tex`) and `results/data_quality/README.md`,
> never invented values. Placeholders in the paper are marked in red as `\TODO{}`.

---

## Task according to slide 18 → where in the paper

| Requirement | Implementation | Section |
|---|---|---|
| Selection of a suitable dataset | 25 dog breeds of Oxford-IIIT Pet | 3.1 |
| Note: check data quality, cleaning, labelling, formatting | `make data-report` | 3.1 |
| ViT: linear probing (retrain only the head) | `vit_b16_head.yaml` | 3.3, 4.1 |
| ViT: LoRA with different parameters | rank 4 / 8 / 16, query/value vs. all layers | 3.3, 4.2 |
| CNN: training of a CNN architecture | ResNet-50, ConvNeXt-T | 3.2, 4.1 |
| Comparison of the models | table + `efficiency.png` | 4 |
| Discuss your results | | 5 |

In addition: full fine-tuning as an upper bound, augmentation comparison (the professor recommends augmentation).

---

## Page budget (slide 16)

| Section | Requirement | Plan |
|---|---|---|
| Abstract | 100–150 words | 150 words |
| 1 Introduction (with concrete contributions) | ½–¾ page | ½ page |
| 2 Related work (at least 5 references) | ¾–1 page | ¾ page |
| 3 Method (dataset, models, parameters) | 1–1½ pages | 1½ pages |
| 4 Results | 1–1½ pages | 1¼ pages |
| 5 Discussion | 1–1½ pages | 1½ pages |
| References, appendix | do not count | – |

---

## Outline

### Abstract
Problem (adapting large pretrained models is expensive) → approach (linear probing, LoRA with
different ranks/layers, full fine-tuning, two CNNs; 25 dog breeds; 3 seeds) → result
(LoRA r=8 96.21 ± 0.24 % with 0.36 % trainable parameters, linear probing 96.03 ± 0.12 % with 0.02 %
on a par; full fine-tuning 95.39 %, worst method ResNet-50 94.22 %). Written out in
`paper/ms1/sec/0_abstract.tex` (in German).

### 1 Introduction
- Motivation: large pretrained ViTs (lecture 03); full fine-tuning is expensive, linear probing possibly too
  weak for fine-grained classes; LoRA as a middle ground.
- Fine-grained task: only one animal species (note of the lecturer), breeds look similar.
- Hypotheses A1–A4 (`docs/CONTEXT.md`, section 3).
- **Concrete contributions:** (1) comparison of linear probing / LoRA / full fine-tuning / CNN under the same
  protocol, (2) LoRA ablation (rank, target layers), (3) cost-benefit analysis (accuracy vs. trainable
  parameters, training time), (4) data quality analysis, (5) documented code.

### 2 Related work (at least 5 references, only relevant ones, check conference/journal)
- ViT (Dosovitskiy 2021), ResNet (He 2016), ConvNeXt (Liu 2022)
- Transfer learning: Kornblith 2019 (linear vs. fine-tuning, among others on Pets), Kumar 2022, AugReg (Steiner 2022)
- LoRA (Hu 2022)
- Type of images: Oxford-IIIT Pet (Parkhi 2012), Stanford Dogs (Khosla 2011)
- Augmentation: RandAugment (Cubuk 2020), Random Erasing (Zhong 2020)

### 3 Method
3.1 **Dataset:** 25 dog breeds, splits, justification (one species, dogs because of twice the amount of data,
25 > 5–10 classes because of enough images per class). Data quality from `results/data_quality/`:
images per breed, colour modes, image sizes, duplicates, share of the dog in the image. Augmentation.
**Fig. 1:** `results/data_quality/examples.png`.
3.2 **Models and training:** ViT-B/16, ResNet-50, ConvNeXt-T; AdamW, wd 0.05, cosine + warmup,
10 epochs, 224 px, 3 seeds, early stopping and selection on validation.
3.3 **Adaptation methods:** linear probing; LoRA with formula `h = Wx + (alpha/r) B A x`, B = 0 at the start,
ranks 4/8/16, query/value vs. all linear layers, merging after training; full fine-tuning.
Justify the learning rates per method.

### 4 Results
- **Tab. 1:** all methods: acc, macro-F1, trainable parameters (absolute and %), training time
  (from `results/ms1/tables.tex`)
- **Fig. 2:** `efficiency.png`: accuracy vs. trainable parameters
- **Tab. 2:** LoRA variants (rank, target layers)
- **Tab. 3:** augmentation none / light / strong
- **Fig. 3:** `validation_curves.png` (convergence)
- Error analysis: `per_breed_f1.png`, most frequent confusions

### 5 Discussion (particularly important to the professor)
- Which method is the best, which the worst, and **why**?
- Is LoRA worth it compared with linear probing? What does a higher rank add? (A1–A3)
- ViT vs. CNN (A4): is the difference larger than the spread across seeds?
- On which data would a different method win (amount of data, similarity to ImageNet, lectures 02/03)?
- Augmentation: does it help with about 2,250 images? "Too much" augmentation (lecture 02)?
- Error analysis: which breeds are confused and why (appearance, data quality)?
- Limitations: one dataset, learning rates not optimised for every method, 3 seeds.
- Conclusion: outlook on the following stations.

### References and appendix (do not count towards the 6 pages)
All references incl. the dataset; appendix e.g. hyperparameter table, data quality table per breed.

---

## Checklist before submission

- [ ] `make station1` ran completely, `results/ms1/REPORT.md` and `results/data_quality/README.md` exist
- [ ] structure and page count according to slide 16, at most 6 pages in the CVPR template (without references, appendix)
- [ ] at least 5 scientific references, only relevant ones, conference/journal checked, dataset as a reference
- [ ] linear probing, LoRA (several parameters) and CNN included and compared
- [ ] all numbers as mean ± std over 3 seeds, selection only on validation (mentioned in the text)
- [ ] the discussion answers "What does this mean?" and "Why is A better than B?"
- [ ] every figure with axis labels and caption
- [ ] **source code documented** (otherwise no points)
- [ ] no models and no images in the repo / in ILIAS
- [ ] git tag `ms1` set, link in the paper
