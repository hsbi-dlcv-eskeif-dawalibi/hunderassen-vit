# Project context

> **Purpose:** Complete context of our project, i.e. module and rules, lecture content,
> research question, dataset, models, experiment plan per milestone, methodology, risks and
> sources. The document serves the team, exam preparation and AI assistants
> (see [`CLAUDE.md`](../CLAUDE.md)) as a knowledge source.
>
> Using the code: [`TECHNICAL.md`](TECHNICAL.md) · submissions per milestone: [`milestones/`](milestones)

---

## Contents

1. [Module and general conditions](#1-module-and-general-conditions)
2. [Lecture content and relation to the project](#2-lecture-content-and-relation-to-the-project)
3. [Research question and hypotheses](#3-research-question-and-hypotheses)
4. [Dataset](#4-dataset)
5. [Models](#5-models)
6. [Experiment plan per milestone](#6-experiment-plan-per-milestone)
7. [Metrics and methodology](#7-metrics-and-methodology)
8. [Schedule, compute budget and risks](#8-schedule-compute-budget-and-risks)
9. [Glossary](#9-glossary)
10. [Sources](#10-sources)

---

## 1. Module and general conditions

| | |
|---|---|
| **Module** | Deep Learning for Computer Vision |
| **Degree programme** | M.Sc. Computer Science, Hochschule Bielefeld (Campus Minden) |
| **Lecturer** | Prof. Dr.-Ing. Jan Rexilius |
| **Scope** | 2 weekly hours of lecture + lab, 10 CP |
| **Form of examination** | Parcoursprüfung (staged examination) with 3 graded stations |
| **Project topic (given)** | *"Understanding and practical application of ViT architectures"* |
| **Team** | Wael Eskeif, Mohammad Tarek Dawalibi |

### Tasks of the three stations (lecture 01, as of 15 October 2026, slides 14 and 18–20)

| Station | Guiding question on the slide | Task on the slide | Weight | Submission |
|---|---|---|---|---|
| **1 "Adaptation"** | How efficiently can a pretrained ViT be adapted to a new task? | Choose a dataset; ViT with **linear probing** (retrain only the head); ViT with **LoRA** (low-rank adaptation with different parameters); train a **CNN**; compare the models; discuss the results. Note: check data quality, data cleaning as far as necessary, labelling, formatting | 30 % | PDF (max. 6 pages, CVPR template) + git link |
| **2 "Compression"** | How much can a ViT be shrunk with knowledge distillation without losing much accuracy? | Model from station 1 as **teacher**; considerably smaller ViT as **student**; train the student with and without distillation; compare with station 1 | 30 % | PDF (max. 6 pages, CVPR template) + git link |
| **3 "Generalization"** | How well can CLIP replace a ViT without task-specific training? | Compare CNN, ViT and **CLIP** (zero-shot, prompts); compare with stations 1 and 2 | 40 % | Talk (max. 10 min) + slides (PDF) + git link |

> This state contains **station 1 and station 2** (section 6); both run with one command: `make all`
> (local/cluster) or `bash scripts/runpod.sh` (RunPod, see [`RUNPOD.md`](RUNPOD.md)). Station 3 will follow.

**Notes from the lecture on 15 October 2026:** source code must be documented (otherwise no
points); do not upload models and images; PDF in German or English; the literature should also
refer to the type of images; the dataset is a reference; results and discussion are
particularly important ("What do the results mean? Why is one method better?"), poor or
mediocre performance is not bad if it is explained well; do augmentation; 224×224;
standard ViT from Hugging Face; take a somewhat larger model in station 1 (teacher for station 2);
5–10 classes recommended, classes do not have to be equally distributed; only one animal species, so that it
gets harder. Compute resources: "Your AI Cluster" (contact: Ms Behrens) or Colab
(resources can be withdrawn, therefore all runs are resumable).

- CVPR template: <https://github.com/cvpr-org/author-kit/releases/tag/CVPR2026-v1(latex)>
- Do **not** upload training images to ILIAS. Station 3: **no points without presenting on site.**

### Rules (slide 13)

- Teams of at most two people. Exchanging ideas and bugs with other groups is allowed.
- **No source code of other groups, no code from external sources** (slide: "e.g. websites,
  generative AI tools such as ChatGPT"). According to clarification (Wael), this targets
  ChatGPT for security reasons. The use of AI tools is disclosed in the appendix of the paper.
- **Attribute external sources**, i.e. papers, websites and books in the code and in presentations.

---

## 2. Lecture content and relation to the project

Short version of the five lectures. For every topic it is stated where it appears in our project.

### 2.1 Lecture 01: organisation, basics of neural networks, hyperparameters

**Classification:** AI ⊃ machine learning ⊃ deep learning ⊃ CNN/transformer, applied to
computer vision. Process models for data science projects: CRISP-DM and TDSP.

**Basics**
- Feature vectors and feature space, images as multidimensional vectors, one-hot encoding.
- Linear regression → perceptron (weighted sum + activation function) → multilayer perceptron
  (fully connected/dense layers, `y = f(Wx + b)`).
- **Activation functions:** linear, sigmoid and tanh (vanishing gradients), **ReLU** (standard in
  deep networks), Swish/SiLU, **softmax** for the output layer.

**Regularisation (against overfitting)**
- L1/L2 regularisation (L2 = **weight decay**), **dropout**, **batch normalisation** (with a
  moving average for inference).
- **Augmentation:** transform images plausibly so that the model becomes invariant. Advanced
  methods: **CutOut, MixUp, CutMix, AugMix**.

**Loss functions:** MSE/MAE (regression), binary cross entropy, **categorical cross entropy**
(multi-class classification, i.e. our case).

**Learning rate and optimisation**
- Learning rate too small: slow progress. Too large: oscillation or instability.
- **Learning rate decay:** constant, step decay, **exponential decay**, training schedules.
- Gradient descent: batch, **SGD**, **mini-batch** (better convergence, larger learning rates).

> **In our project:** cross entropy, AdamW with weight decay 0.05, cosine schedule with warmup,
> augmentation presets `none` / `light` (default: random resized crop + horizontal flip) /
> `strong` (additionally RandAugment and random erasing = CutOut). No vertical flip and no
> hue change, because orientation and coat colour are breed features; station 1 compares the three
> presets. Every number is a mean over 3 seeds, selection happens only on the validation split.

### 2.2 Lecture 02: CNN, architectures, transfer learning

**Convolution instead of fully connected:** an FC network on a 1000×1000 RGB image would have about 3 bn
weights. Convolutions share weights across the whole image and are therefore
translation invariant. Important terms: filter/kernel, feature maps, padding (valid/same),
stride, 1×1 convolution (change channels, non-linearity), pooling (max/average), receptive field
(enlarged by depth, stride/pooling, dilated convolutions).

**Architectures (chronological)**

| Network | Core idea |
|---|---|
| LeNet | digit recognition, about 61.7k parameters |
| AlexNet | first big CNN success: ReLU, dropout, augmentation, about 60 million parameters |
| VGG | "bigger is better", only 3×3 filters |
| GoogLeNet/Inception | several filter sizes in parallel (1×1, 3×3, 5×5), global average pooling instead of FC |
| ResNet | **residual blocks** `f(x) = x + g(x)`, bottleneck blocks, very deep networks (152 layers) |
| MobileNet v1/v2 | **depthwise separable convolution** (8–9× cheaper), inverted residuals, linear bottlenecks |
| EfficientNet | scaling of depth, width and resolution found by NAS |

**Reducing complexity:** quantisation, **pruning** (weight, neuron, filter), **knowledge
distillation** (Hinton et al. 2014), removing FC layers, reducing the number of kernels and channels.

**Practical strategies:** check loss and labels, visualise metrics, same preprocessing for
train and test, balance the data, at least 1000 images per class. Model selection: first
overfit on little data, then determine the learning rate, then train several models briefly,
and the best one longer.

**Transfer learning:** adapt a pretrained network instead of training from scratch. The choice of method
depends on the **dataset size** and the **similarity to the original dataset**. Procedure: start with
the last layer and unfreeze further layers step by step, or fine-tune with a very
small learning rate.

> **In our project:** ResNet-50 (residual blocks) and ConvNeXt-T as CNN references in MS1,
> transfer learning of all models from ImageNet, fine-tuning strategies `head` / `last_n:k` / `all`,
> **knowledge distillation** in station 2 (ViT and ConvNeXt teacher → DeiT-Ti/S), parameters, FLOPs and latency (`benchmark.py`).

### 2.3 Lecture 03: transformers and vision transformers (core of the project)

**Transformer (Vaswani et al., NIPS 2017):** input embedding (tokenisation → vectors),
**positional encoding** (transformers see sets, not sequences), **attention**, feed-forward network,
layer normalisation, residual connections. Variants: encoder-only (BERT, classification),
decoder-only (GPT), encoder-decoder.

**Scaled dot-product attention**

```
Q = X·W_Q,  K = X·W_K,  V = X·W_V          (learned weight matrices)
A = softmax( Q·Kᵀ / √d_k )                 (attention weight matrix)
out = A·V
```

Multi-head attention computes this in parallel in several "heads".

**From image to token**
- *Self-attention in CNNs* (non-local networks, CVPR 2018): global context, but expensive.
- *Pixel = token* (iGPT, ICML 2020): 224×224 gives 50,176 tokens, extremely inefficient.
- ***Patch = token* (ViT):** 224×224 with 16×16 patches gives **196 tokens**.

**Vision Transformer (ViT)**
1. Patch flatten: 16×16×3 → 1×768.
2. **Linear projection** to the embedding dimension D.
3. **Position embedding** (learnable or fixed) + **[CLS] token**.
4. Transformer encoder (L blocks).
5. **MLP head** on the [CLS] output → logits.

Variants: B(ase), L(arge), H(uge). ViTs need **a lot of data** (ImageNet-1k < 21k < JFT-300M).

**Training of ViTs (AugReg study):** augmentation (Mixup, RandAugment) and regularisation
(dropout, stochastic depth, weight decay) are **decisive with limited data**. Larger
patches can help. With little data: more epochs + AugReg.

**Fine-tuning strategy by amount of data (slide "ViT – Finetuning")**

| Amount of data | Strategy |
|---|---|
| small (< 10k) | train only the head / layers with a very small LR |
| medium (10k–50k) | freeze the first blocks, train the rest |
| large (> 50k) | full fine-tuning |

Classifier head, learning rate and training settings can be adapted. **Patch size and architecture
cannot easily be changed.** This is relevant for the patch size experiment in MS2!

> The 25 dog breeds of Oxford-IIIT Pet have about 2,250 training images, i.e. *small*. According to the slide,
> "train only the head" would be appropriate. In MS1 we compare exactly this with partial (last 4 blocks) and
> full fine-tuning.

**Improving ViT**
- **Distillation / DeiT** (Touvron et al., ICML 2021): a large teacher model trains a
  smaller student model. `L = α·L_student + (1−α)·L_distill` with temperature-scaled softmax
  and KL divergence. **DeiT = ViT + distillation token + CNN teacher.**
- **Swin Transformer:** hierarchical, 4×4 patches, **(shifted) window attention**: attention only
  within local windows, the windows are shifted. The 2D structure is preserved as in CNNs.
- **MobileViT:** combination of MobileNetV2 blocks and transformers, for mobile devices.
- **ConvNeXt** (CVPR 2022): ResNet-50 "modernised" step by step (Swin-like stages,
  4×4 stem, inverted bottleneck, 7×7 kernels, GELU, LayerNorm). A pure CNN on
  transformer level.

> **In our project:** ViT-B/16 in station 1 (linear probing, LoRA, full fine-tuning). In station 2
> it is compressed by **distillation** into **DeiT-Ti/S**, station 3 compares with **CLIP** (ViT encoder,
> image-text training). **Attention rollout** visualises the attention (`make explain`). Swapping components
> (positional encoding, conv stem) and Swin are optional (`configs/extra/`).

### 2.3b Parameter-efficient fine-tuning: LoRA (station 1, slide 18)

According to the plan (slide 17), the lecture block "ViT, SSL, VLM, fine-tuning" is still to come. The key points:

- **Linear probing:** freeze the backbone, train only a new linear head. Cheap, but the
  features stay those of ImageNet (lecture 02: "start with the last layer").
- **LoRA** (Hu et al., ICLR 2022): the pretrained weight matrix `W` stays frozen, only a
  change of low rank `ΔW = B·A` with `A ∈ R^(r×d_in)`, `B ∈ R^(d_out×r)`, `r ≪ d` is learned:
  `h = W·x + (alpha/r)·B·A·x`. `B` starts at 0, so training begins exactly at the pretrained
  model. For ViT-B/16 with r = 8 on query/value this is about 0.3 M instead of 86 M parameters.
  After training, `B·A` is added into `W` ("merging"): no additional inference cost.
- **Full fine-tuning:** all weights; according to lecture 03 only recommended for large datasets (> 50k).

> **In our project:** our own, documented LoRA implementation in `src/animal_vit/lora.py`
> (tested in `tests/test_lora.py`), comparison of rank and target layers.

### 2.4 Lecture 04: detection, segmentation, bias and fairness

**Object detection = classification + localisation** (bounding box `x, y, w, h`)
- Sliding window → **selective search** (hierarchical grouping by colour, texture, size and
  shape) → region proposals.
- **IoU** (intersection over union / Jaccard), **non-maximum suppression**, **anchor boxes**.
- Two-stage: **R-CNN** (CNN features + one SVM per class, slow) → **Fast R-CNN** (RoI pooling) →
  **Faster R-CNN** (region proposal network with 3 scales × 3 aspect ratios). Extensions:
  Mask R-CNN, DensePose.
- One-stage: **YOLO** (S×S grid, anchor boxes per cell, class probabilities, NMS). Much
  faster, somewhat less accurate.

**Segmentation:** semantic (every pixel gets a class), instance-based, panoptic.
**Fully convolutional networks** with down- and upsampling (unpooling, max-unpooling,
**transposed convolutions**), **U-Net**.

**Bias and fairness**
- Bias arises along the whole chain: human bias → collecting data → labelling → training →
  evaluating → deploying → monitoring.
- Common kinds: **selection bias** (data do not match the real distribution), reporting bias,
  automation bias, implicit bias.
- Examples: prototypes ("yellow bananas"), gender bias ("doctor"/"CEO"), geographic distribution
  of ImageNet and Open Images.
- **"Neural networks can learn anything":** 100 % train accuracy even with random labels
  (Zhang et al., ICLR 2017). High accuracy therefore does not prove that the right thing was learned.
- Countermeasures: more or more balanced data, involve experts, look at outliers,
  observe performance over time.

> **In our project:** the core question *"What does the model really learn?"* is answered with the
> **segmentation masks** of Oxford-IIIT Pet. The background variants test for
> shortcut learning or selection bias (some breeds are typically photographed in a certain
> environment, e.g. St. Bernards in the snow, Newfoundlands by the water), and
> foreground focus measures whether the saliency lies on the animal.

### 2.5 Lecture 05: style transfer, autoencoders, GANs, Siamese networks

**Neural style transfer:** a new image `x` minimises `L_style(x) + L_content(x)`.
- **Content loss:** difference of the feature maps of a chosen layer.
- **Style loss:** difference of the **Gram matrices** `G_km = Σ f_k · f_m` over several layers, i.e.
  which features occur together (texture).

**Autoencoder (unsupervised):** encoder → low-dimensional latent space → decoder reconstructs.
Applications: denoising, anomaly detection, colourisation, image search. Examples as FC and
convolutional autoencoders (`Conv2DTranspose`).

**GANs** (Goodfellow et al., NIPS 2014): generator G produces fakes, discriminator D distinguishes
real and fake. Min-max game `min_G max_D log D(x) + log(1 − D(G(z)))`. There are very many
variants.

**Verification vs. recognition:** 1:1 matching vs. 1:N classification. Classification scales
poorly with new identities, hence **similarity learning** with **Siamese networks** (shared
weights, embeddings, distance). **Contrastive loss** (similar pairs together, dissimilar ones apart up to
margin m) and **triplet loss** (anchor, positive, negative with margin α,
**hard negative mining**, offline/online triplet generation).

> **In our project:** **neural style transfer** (Gatys, Gram matrices) produces cue-conflict images:
> the shape of one breed with the texture of another. From this follows the **shape bias** of every
> model.

---

---

## 3. Research question and hypotheses

### Guiding question of station 1 (slide 14)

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

### Additional analyses: what do the models see? (optional, `make analysis`)

Modern ViTs and CNNs reach similar accuracies. Accuracy alone, however,
does not say *what* a model bases its decision on (lecture 04: "neural networks
can learn anything"). We measure this with three tools that come directly from the lectures:

| Tool | Measures | Lecture |
|---|---|---|
| **Background variants** (segmentation masks) | Does the model rely on the animal or on the context? | 04 (bias, segmentation) |
| **Cue-conflict images** (style transfer) | Does the model decide by shape or by texture? | 05 (style transfer) |
| **Saliency** (attention rollout, Grad-CAM) + foreground focus | Where does the model look? | 03 (attention) |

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

## 4. Dataset

**Oxford-IIIT Pet** (Parkhi et al., CVPR 2012) · <https://www.robots.ox.ac.uk/~vgg/data/pets/> · license **CC BY-SA 4.0**

| Property | Value |
|---|---|
| Classes | **25 dog breeds** (`data.species: dogs`). The dataset additionally contains 12 cat breeds, which we do not use. |
| Images | about 4,980 dog images (about 200 per breed), whole dataset 7,349 |
| Official splits (dogs only) | `trainval` about 2,500 · `test` about 2,490 |
| Our splits | `train` about 2,250 · `validation` about 250 (10 % per class from trainval, stratified, `split_seed=0`) · `test` about 2,490 |
| Annotations | class label + **trimap** per image (1 = animal, 2 = background, 3 = border) |
| Download | `make data` (torchvision, about 800 MB) |

**Why this dataset and only dogs?**
1. **Masks for every image.** This makes background tests and foreground focus *quantitatively*
   measurable, not just shown as example images.
2. **Fine-grained.** We use only one animal species (note of the lecturer): dog breeds look
   similar, the task becomes harder, and dog vs. cat cannot serve as a shortcut.
   Breeds differ in shape (ears, snout, build) *and* texture (coat pattern,
   colour). Ideal for the question of shape vs. texture.
   Dogs rather than cats, because with about 4,980 images they have twice as much data.
   The 25 classes exceed the recommended 5–10 classes. This has to be justified in the paper
   (fine-grained task, enough images per class).
3. **Small (< 10k images).** Exactly the case in which the lecture warns against ViTs without good
   pretraining. Fine-tuning strategies thereby become relevant.
4. **Openly licensed and reproducible**: one command, the same splits for everyone.

**Data quality (MS1 task "check the quality of your data")**
- The classes are nearly balanced (about 100 test images per class).
- Known peculiarities: a few grayscale/CMYK images (converted to RGB), some images
  with several animals, trimaps inaccurate at fine structures (fur, whiskers). The border region
  counts as animal in our case.
- **Possible selection bias:** some breeds are typically photographed in a certain environment
  (snow, water, meadow, dog show). This is exactly what the variant `background` checks.

---

## 5. Models

All models are ImageNet-pretrained and fine-tuned with the same pipeline (Hugging Face `Trainer`).

| Model | Checkpoint | Type | Parameters | Role |
|---|---|---|---|---|
| ResNet-50 | `microsoft/resnet-50` | CNN, residual blocks | 25 M | MS1: classic CNN |
| ConvNeXt-T | `facebook/convnext-tiny-224` | modernised CNN | 28 M | MS1: strong CNN; MS3: **teacher** |
| ViT-B/16 | `google/vit-base-patch16-224` | ViT, global attention | 86 M | station 1: linear probing, LoRA, full fine-tuning; station 2: **teacher** (larger model, as recommended) |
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

## 6. Experiment plan per milestone

Every configuration runs with **3 seeds** (`SEEDS="1 2 3"`). All commands are in the
[`Makefile`](../Makefile), all parameters in [`configs/`](../configs).

### Station 1: Adaptation (`make station1`)

**ViT-B/16: adaptation methods** (`make ms1-vit`)

| Method | Config | Trains | Learning rate |
|---|---|---|---|
| Linear probing | `configs/ms1/vit_b16_head.yaml` | classification head only (about 0.02 M) | 1e-3 |
| LoRA r = 4 | `configs/ms1/vit_b16_lora_r4.yaml` | rank-4 updates in query/value + head | 5e-4 |
| LoRA r = 8 | `configs/ms1/vit_b16_lora_r8.yaml` | rank 8, query/value + head | 5e-4 |
| LoRA r = 16 | `configs/ms1/vit_b16_lora_r16.yaml` | rank 16, query/value + head | 5e-4 |
| LoRA r = 8, all layers | `configs/ms1/vit_b16_lora_r8_all.yaml` | rank 8 in q, k, v, attention output, both MLP layers + head | 5e-4 |
| Full fine-tuning (reference) | `configs/ms1/vit_b16.yaml` | all 86 M parameters | 5e-5 |

"Different parameters" for LoRA (slide 18): rank r (4, 8, 16) and the adapted layers
(query/value as in the LoRA paper vs. all linear layers). alpha = 2r, i.e. the same scaling alpha/r.
After training, LoRA is merged into the weights (`src/animal_vit/lora.py`): the same
inference cost as the base ViT, and the model can be loaded directly as a teacher in station 2.

**CNN** (slide: "training of a CNN architecture", full fine-tuning, same protocol)

| Model | Config |
|---|---|
| ResNet-50 | `configs/ms1/resnet50.yaml` |
| ConvNeXt-T | `configs/ms1/convnext_t.yaml` |

**Augmentation** (`make ms1-augment`): LoRA r = 8 with `none` / `light` (default) / `strong`
(RandAugment + random erasing). Shows whether and how much augmentation helps with about 2,250 training images.

**Data quality** (`make data-report`): images per breed, colour modes, image sizes, duplicates,
share of the dog in the area → `results/data_quality/README.md`.

**Report to write from** (`make report-ms1`): `results/ms1/REPORT.md` with all tables, ranking,
gaps compared with the spread across seeds, LoRA comparison, augmentation, cost and error analysis;
plus `efficiency.png` (accuracy vs. trainable parameters), `validation_curves.png`,
`per_breed_f1.png` and `tables.tex` for the paper. Every run additionally has `runs/<name>/README.md`.

### Additional: why above 90 %? (`make why`, part of `make all`)

The models reach 90–96 % on 25 breeds. This block tests five possible explanations with experiments
and writes `results/why/REPORT.md`. Every check is tied to a lecture:

| # | Check | Implementation | Lecture |
|---|---|---|---|
| 1 | Contribution of pretraining | ViT-B/16 and ResNet-50 without pretrained weights (`configs/why/`, `model.pretrained: false`), 3 seeds | 02 transfer learning, "≥ 1000 images/class"; 03 ViTs need a lot of data |
| 2 | Prior knowledge from ImageNet | 22 of the 25 breeds are ImageNet-1k classes; original heads of the checkpoints **without training** on these breeds; F1 of the 3 breeds without an ImageNet class | 02 similarity to the original dataset; 03 fine-tuning by amount of data |
| 3 | Leakage | near duplicates test ↔ train/validation via CLIP embeddings, accuracy without them | 02 practical strategies; 04 "high accuracy proves nothing"; 05 embeddings/image search |
| 4 | Separability of the features | linear probe on frozen ImageNet features with 1–16 images per breed, next to CLIP | 02 "start with the last layer"; 05 similarity learning |
| 5 | Remaining error | bully breeds as a hard subset, images that are wrong in all seeds (label noise?) | 02 "check labels"; 04 outliers, labelling bias |

### Additional: why this breed and not the other? (`make explain`, part of `make all`)

Explanation methods for the teachers of station 2 (best ViT and best CNN) and the second CNN,
result `results/explain/REPORT.md`. Relation: attention visualisation (lecture 03), "What does the
model really learn?" (lecture 04).

| Analysis | Method | Source / library |
|---|---|---|
| Contrastive maps for the most frequent confusions (A against B) | Grad-CAM with target `logit_A − logit_B` | Selvaraju et al. 2017, pytorch-grad-cam; Prabhushankar et al. 2020 |
| Independent check without gradients | occlusion (grey window) | Zeiler & Fergus 2014, Captum |
| ViT attention | attention rollout (own code) | Abnar & Zuidema 2020 |
| Head, rest of the dog or background? | share of saliency in the annotated head box (trainval only → validation split) | Parkhi et al. 2012 |
| Is the explanation correct? | deletion test against random deletion | Petsiuk et al. 2018 |
| Do ViT and CNN look at the same thing? | IoU of the most important 20 % | own evaluation |

External libraries (pytorch-grad-cam, Captum) and AI assistance are named in the paper (slide 13, clarify with
the lecturer beforehand).

### Optional additional analyses (`make extra`, `make analysis`)

Removing/shuffling position embeddings, conv stem and Swin-T (`configs/extra/`) as well as shape bias and
saliency stem from the earlier planning. They are runnable but do not belong to any station.

---

## 7. Metrics and methodology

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

## 8. Schedule, compute budget and risks

### Compute budget (estimate, one modern GPU)

| Step | Runs | Time (approx.) |
|---|---|---|
| Station 1 | 8 methods × 3 seeds + augmentation 2 × 3 seeds | about 5–7 h (LoRA and linear probing are faster than full fine-tuning) |
| Station 2 | 30 runs (small students, 15 epochs each) + 9 sweep runs | about 2–3 h |
| Station 3 | inference only (CLIP) + linear probe + variants | about 0.5–1 h |
| Optional: additional analyses | `make extra analysis cue-conflict` | about 4–5 h |

### Schedule

| Phase | Content | Result |
|---|---|---|
| Week 1 | setup, `make data`, `make debug`, MS1 trainings | MS1 tables |
| Week 2 | MS1 analyses, MS1 paper | **submission MS1** |
| Week 3 | MS2 trainings and analyses | MS2 tables |
| Week 4 | MS2 paper | **submission MS2** |
| Week 5 | MS3 trainings, distillation, overall comparison | MS3 figures |
| Week 6 | slides, rehearsal | **MS3 talk** |

### Risks (project checklist, lecture 01)

| Risk | Likelihood | Impact | Measure |
|---|---|---|---|
| No/too little GPU access | medium | high | clarify early; if need be 1 seed + DeiT-S/ResNet-50 instead of ViT-B |
| Differences are within the noise | medium | medium | 3 seeds, report effect sizes, "no difference" is also a result |
| Style transfer too slow | low | medium | `--per-class 5`, `--steps 200` |
| Conv stem does not converge | medium | medium | higher LR for the stem or longer training, report the result anyway |
| Trimaps inaccurate | low | low | border counts as animal, mention the effect in the discussion |
| PyTorch MPS bug when training on Apple GPUs (full ViT fine-tuning) | low | low | train on CUDA (RunPod); on the Mac, `make smoke` uses the CPU automatically |

---

## 9. Glossary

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

## 10. Sources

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
