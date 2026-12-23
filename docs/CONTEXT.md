# Project context

> Research questions, data, models, experiments and methodology of the study.
> Results per station: [`milestones/`](milestones) · structure of the code: [`ARCHITECTURE.md`](ARCHITECTURE.md)

## Contents

1. [Context](#1-context)
2. [Research question and hypotheses](#2-research-question-and-hypotheses)
3. [Dataset](#3-dataset)
4. [Models](#4-models)
5. [Experiments per station](#5-experiments-per-station)
6. [Metrics and methodology](#6-metrics-and-methodology)
7. [Glossary](#7-glossary)
8. [Sources](#8-sources)

---

## 1. Context

| | |
|---|---|
| **Module** | Deep Learning for Computer Vision |
| **Degree programme** | M.Sc. Computer Science, Hochschule Bielefeld (Campus Minden) |
| **Lecturer** | Prof. Dr.-Ing. Jan Rexilius |
| **Project topic** | *"Understanding and practical application of ViT architectures"* |
| **Team** | Wael Eskeif, Mohammad Tarek Dawalibi |

The study has three stations: adaptation of a pretrained ViT, compression by knowledge distillation, and
generalization with CLIP. Stations 1 and 2 are complete (section 5); station 3 will follow.

---

## 2. Research question and hypotheses

### Guiding question of station 1

> **How efficiently can a pretrained ViT be adapted to a new task?**
> Concretely: how much accuracy do linear probing and LoRA with different parameters reach on
> 25 dog breeds compared with full fine-tuning and with CNNs, and what do they cost
> (trainable parameters, training time)?

**Hypotheses of station 1**

| # | Hypothesis | Measure |
|---|---|---|
| **A1** | LoRA reaches almost the accuracy of full fine-tuning with < 1 % trainable parameters (gap < 2 percentage points). | test acc, trainable parameters |
| **A2** | Linear probing is clearly worse than LoRA on fine-grained breeds, because the frozen ImageNet features do not separate breed details enough. | test acc, macro-F1 |
| **A3** | A higher LoRA rank hardly improves anything from r = 8 on (diminishing returns); adapting all linear layers adds more than a higher rank. | acc per rank / target layers |
| **A4** | The best ViT and the CNNs are close in accuracy (< 2 percentage points). | test acc |

### Additional analyses: what do the models see? (optional)

Modern ViTs and CNNs reach similar accuracies. Accuracy alone, however,
does not say *what* a model bases its decision on. We measure this with three tools:

| Tool | Measures |
|---|---|
| **Background variants** (segmentation masks) | Does the model rely on the animal or on the context? |
| **Cue-conflict images** (style transfer) | Does the model decide by shape or by texture? |
| **Saliency** (attention rollout, Grad-CAM) + foreground focus | Where does the model look? |

### Hypotheses of the additional analyses (earlier planning)

| # | Hypothesis | Tested in |
|---|---|---|
| **H1** | ViTs and CNNs reach a comparable accuracy on Oxford-IIIT Pet (difference < 2 percentage points). | MS1 |
| **H2** | ViTs have a **higher shape bias** and are more robust against patch shuffle than CNNs. | MS1 |
| **H3** | CNNs react more strongly to background replacement (`mixed_random`) than ViTs. | MS1 |
| **H4** | Without position embeddings the accuracy of the ViT drops only a little, but its shape bias clearly. Without spatial order only texture remains. | MS2 |
| **H5** | A conv stem makes the ViT more CNN-like: lower shape bias, stronger background dependence. | MS2 |
| **H6** | Swin (local window attention) behaves between ViT and CNN in the analyses. | MS3 |
| **H7** | A DeiT distilled from ConvNeXt inherits not only accuracy but also the "way of seeing" of the teacher (shape bias, foreground focus). | MS3 |

The hypotheses are deliberately worded so that they can be refuted. A "no" is just as
valid a result as a "yes".

---

## 3. Dataset

**Oxford-IIIT Pet** (Parkhi et al., CVPR 2012) · <https://www.robots.ox.ac.uk/~vgg/data/pets/> · license **CC BY-SA 4.0**

| Property | Value |
|---|---|
| Classes | **25 dog breeds** (`data.species: dogs`). The dataset additionally contains 12 cat breeds, which we do not use. |
| Images | about 4,980 dog images (about 200 per breed), whole dataset 7,349 |
| Official splits (dogs only) | `trainval` about 2,500 · `test` about 2,490 |
| Our splits | `train` about 2,250 · `validation` about 250 (10 % per class from trainval, stratified, `split_seed=0`) · `test` about 2,490 |
| Annotations | class label + **trimap** per image (1 = animal, 2 = background, 3 = border) |
| Download | via torchvision, about 800 MB |

**Why this dataset and only dogs?**
1. **Masks for every image.** This makes background tests and foreground focus *quantitatively*
   measurable, not just shown as example images.
2. **Fine-grained.** We use only one animal species: dog breeds look
   similar, the task becomes harder, and dog vs. cat cannot serve as a shortcut.
   Breeds differ in shape (ears, snout, build) *and* texture (coat pattern,
   colour). Ideal for the question of shape vs. texture.
   Dogs rather than cats, because with about 4,980 images they have twice as much data.
3. **Small (< 10k images).** Exactly the case in which ViTs without good
   pretraining struggle. Fine-tuning strategies thereby become relevant.
4. **Openly licensed and reproducible**: one command, the same splits for everyone.

**Data quality**
- The classes are nearly balanced (about 100 test images per class).
- Known peculiarities: a few grayscale/CMYK images (converted to RGB), some images
  with several animals, trimaps inaccurate at fine structures (fur, whiskers). The border region
  counts as animal in our case.
- **Possible selection bias:** some breeds are typically photographed in a certain environment
  (snow, water, meadow, dog show). This is exactly what the variant `background` checks.

---

## 4. Models

All models are ImageNet-pretrained and fine-tuned with the same pipeline (Hugging Face `Trainer`).

| Model | Checkpoint | Type | Parameters | Role |
|---|---|---|---|---|
| ResNet-50 | `microsoft/resnet-50` | CNN, residual blocks | 25 M | MS1: classic CNN |
| ConvNeXt-T | `facebook/convnext-tiny-224` | modernised CNN | 28 M | MS1: strong CNN; MS3: **teacher** |
| ViT-B/16 | `google/vit-base-patch16-224` | ViT, global attention | 86 M | station 1: linear probing, LoRA, full fine-tuning; station 2: **teacher** |
| DeiT-Ti/16 | `facebook/deit-tiny-patch16-224` | small ViT | 5.7 M | station 2: **student** (15× smaller than the teacher) |
| DeiT-S/16 | `facebook/deit-small-patch16-224` | small ViT | 22 M | station 2: **student** (4× smaller) |
| CLIP ViT-B/32 · B/16 · L/14 | `openai/clip-vit-{base-patch32,base-patch16,large-patch14}` | image-text model | 88 M · 86 M · 304 M (image encoder) | station 3: zero-shot without training |
| Swin-T | `microsoft/swin-tiny-patch4-window7-224` | hierarchical ViT | 28 M | optional (`configs/extra`) |

**Reasons for the station 2 students:** DeiT uses the same architecture as the teacher (ViT, patch 16,
224 px), just narrower. Differences therefore come from size and distillation, not from
a different architecture. DeiT was moreover developed precisely for data-efficient training and distillation
(Touvron et al. 2021).

**Reasons for the CLIP models:** ViT-B/16 has the same type of image encoder and the same size as the
station 1 ViT. This is the most direct comparison "with vs. without task-specific training". B/32 and
L/14 show the influence of patch size and model size.

---

## 5. Experiments per station

Every configuration runs with **3 seeds** (`SEEDS="1 2 3"`). All parameters are in [`configs/`](../configs).

### Station 1: Adaptation

**ViT-B/16: adaptation methods**

| Method | Config | Trains | Learning rate |
|---|---|---|---|
| Linear probing | `configs/ms1/vit_b16_head.yaml` | classification head only (about 0.02 M) | 1e-3 |
| LoRA r = 4 | `configs/ms1/vit_b16_lora_r4.yaml` | rank-4 updates in query/value + head | 5e-4 |
| LoRA r = 8 | `configs/ms1/vit_b16_lora_r8.yaml` | rank 8, query/value + head | 5e-4 |
| LoRA r = 16 | `configs/ms1/vit_b16_lora_r16.yaml` | rank 16, query/value + head | 5e-4 |
| LoRA r = 8, all layers | `configs/ms1/vit_b16_lora_r8_all.yaml` | rank 8 in q, k, v, attention output, both MLP layers + head | 5e-4 |
| Full fine-tuning (reference) | `configs/ms1/vit_b16.yaml` | all 86 M parameters | 5e-5 |

The LoRA variants differ in rank r (4, 8, 16) and in the adapted layers
(query/value as in the LoRA paper vs. all linear layers). alpha = 2r, i.e. the same scaling alpha/r.
After training, LoRA is merged into the weights (`src/animal_vit/lora.py`): the same
inference cost as the base ViT, and the model can be loaded directly as a teacher in station 2.

**CNN** (full fine-tuning, same protocol)

| Model | Config |
|---|---|
| ResNet-50 | `configs/ms1/resnet50.yaml` |
| ConvNeXt-T | `configs/ms1/convnext_t.yaml` |

**Augmentation:** LoRA r = 8 with `none` / `light` (default) / `strong`
(RandAugment + random erasing). Shows whether and how much augmentation helps with about 2,250 training images.

**Data quality:** images per breed, colour modes, image sizes, duplicates,
share of the dog in the area → `results/data_quality/README.md`.

**Report:** `results/ms1/REPORT.md` with all tables, ranking,
gaps compared with the spread across seeds, LoRA comparison, augmentation, cost and error analysis;
plus `efficiency.png` (accuracy vs. trainable parameters), `validation_curves.png`,
`per_breed_f1.png` and `tables.tex` for the paper. Every run additionally has `runs/<name>/README.md`.

### Additional: why above 90 %?

The models reach 90–96 % on 25 breeds. This block tests five possible explanations with experiments
and writes `results/why/REPORT.md`:

| # | Check | Implementation |
|---|---|---|
| 1 | Contribution of pretraining | ViT-B/16 and ResNet-50 without pretrained weights (`configs/why/`, `model.pretrained: false`), 3 seeds |
| 2 | Prior knowledge from ImageNet | 22 of the 25 breeds are ImageNet-1k classes; original heads of the checkpoints **without training** on these breeds; F1 of the 3 breeds without an ImageNet class |
| 3 | Leakage | near duplicates test ↔ train/validation via CLIP embeddings, accuracy without them |
| 4 | Separability of the features | linear probe on frozen ImageNet features with 1–16 images per breed, next to CLIP |
| 5 | Remaining error | bully breeds as a hard subset, images that are wrong in all seeds (label noise?) |

### Additional: why this breed and not the other?

Explanation methods for the teachers of station 2 (best ViT and best CNN) and the second CNN,
result `results/explain/REPORT.md`.

| Analysis | Method | Source / library |
|---|---|---|
| Contrastive maps for the most frequent confusions (A against B) | Grad-CAM with target `logit_A − logit_B` | Selvaraju et al. 2017, pytorch-grad-cam; Prabhushankar et al. 2020 |
| Independent check without gradients | occlusion (grey window) | Zeiler & Fergus 2014, Captum |
| ViT attention | attention rollout (own code) | Abnar & Zuidema 2020 |
| Head, rest of the dog or background? | share of saliency in the annotated head box (trainval only → validation split) | Parkhi et al. 2012 |
| Is the explanation correct? | deletion test against random deletion | Petsiuk et al. 2018 |
| Do ViT and CNN look at the same thing? | IoU of the most important 20 % | own evaluation |

External libraries (pytorch-grad-cam, Captum) and AI assistance are named in the paper.

### Optional additional analyses

Removing/shuffling position embeddings, conv stem and Swin-T (`configs/extra/`) as well as shape bias and
saliency stem from the earlier planning. They are runnable but do not belong to any station.

---

## 6. Metrics and methodology

| Metric | Definition | Source |
|---|---|---|
| Accuracy, **macro-F1** | standard; macro-F1 weights all breeds equally | `metrics.json` |
| **ECE** | expected calibration error (15 bins): deviation of confidence vs. hit rate | `metrics.json` |
| Accuracy per variant | `original`, `foreground`, `background`, `mixed_random`, `grayscale`, `patch_shuffle_4/8` | `variants.csv` |
| **Background gap** | `acc(original) − acc(mixed_random)`: how much the context accounts for | from `variants.csv` |
| **Shape bias** | shape decisions / (shape + texture decisions) on cue-conflict images | `shape_bias.json` |
| **Foreground focus** | saliency mass on the animal / share of the animal in the area (1 = proportional, > 1 = focused) | `saliency.json` |
| Cost | parameters, GFLOPs (1 image, 224 px), latency (median, batch 1 and 32) | `efficiency.json` |

**Rules for clean results:**
1. **Model selection only on `validation`.** `test` is evaluated exactly once per run.
2. **3 seeds** per configuration; mean ± standard deviation is reported.
3. Only interpret differences if they are larger than the spread across seeds. With about 2,490 test images
   the standard error of the accuracy is around ±0.6 percentage points.
4. **Same budget for all:** same epochs, same optimizer (AdamW, wd 0.05, cosine with 10 %
   warmup), same resolution (224 px). The exception is the conv stem (new layers need more
   epochs; this is reported as such).
5. Variants and cue-conflict images are seeded, so all models see identical inputs.

---

## 7. Glossary

| Term | Explanation |
|---|---|
| **Patch embedding** | linear projection of a 16×16×3 image patch to the embedding dimension |
| **Conv stem** | small convolution block instead of the patch projection (CNN-like input stage) |
| **Position embedding** | learned vector per patch position. Without it the transformer is blind to order |
| **[CLS] token** | additional token whose output is classified |
| **Attention rollout** | multiplication of the attention matrices of all layers. Shows which patches flow into the [CLS] token |
| **Grad-CAM** | gradient-weighted activation map of the last feature map |
| **Cue conflict** | image with the shape of class A and the texture of class B |
| **Shape bias** | share of shape decisions on cue-conflict images |
| **Foreground focus** | saliency mass on the animal relative to its area |
| **Knowledge distillation** | the student additionally learns the soft predictions of a teacher |
| **Swin** | hierarchical ViT with attention in (shifted) local windows |
| **ECE** | expected calibration error, measures how well confidence matches the hit rate |

---

## 8. Sources

**Lecture:** "Deep Learning for Computer Vision", Prof. Dr.-Ing. Jan Rexilius, HSBI, winter semester 2026/27, slide sets 01–05.

**Dataset:** Parkhi, Vedaldi, Zisserman, Jawahar. *Cats and Dogs.* CVPR 2012.

**Models**
- Dosovitskiy et al. *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* ICLR 2021.
- Touvron et al. *Training data-efficient image transformers & distillation through attention.* ICML 2021.
- Liu et al. *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows.* ICCV 2021.
- Liu et al. *A ConvNet for the 2020s.* CVPR 2022.
- He et al. *Deep Residual Learning for Image Recognition.* CVPR 2016.

**Methods**
- Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022.
- Kornblith, Shlens, Le. *Do Better ImageNet Models Transfer Better?* CVPR 2019.
- Kumar et al. *Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution.* ICLR 2022.
- Cubuk et al. *RandAugment: Practical Automated Data Augmentation with a Reduced Search Space.* CVPR Workshops 2020.
- Zhong et al. *Random Erasing Data Augmentation.* AAAI 2020.
- Khosla et al. *Novel Dataset for Fine-Grained Image Categorization: Stanford Dogs.* CVPR Workshop FGVC 2011.
- Hinton, Vinyals, Dean. *Distilling the Knowledge in a Neural Network.* 2015.
- Xiao et al. *Early Convolutions Help Transformers See Better.* NeurIPS 2021.
- Gatys, Ecker, Bethge. *Image Style Transfer Using Convolutional Neural Networks.* CVPR 2016.
- Geirhos et al. *ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness.* ICLR 2019.
- Xiao, Engstrom, Ilyas, Madry. *Noise or Signal: The Role of Image Backgrounds in Object Recognition.* ICLR 2021.
- Naseer et al. *Intriguing Properties of Vision Transformers.* NeurIPS 2021.
- Abnar & Zuidema. *Quantifying Attention Flow in Transformers.* ACL 2020.
- Selvaraju et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV 2017.
- Guo et al. *On Calibration of Modern Neural Networks.* ICML 2017.
- Steiner et al. *How to train your ViT? Data, Augmentation, and Regularization in Vision Transformers.* TMLR 2022.

**Software:** PyTorch, torchvision, Hugging Face `transformers`, scikit-learn.
