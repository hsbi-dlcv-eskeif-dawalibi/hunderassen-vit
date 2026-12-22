# Why above 90 %? Evidence from experiments

Generated automatically by `scripts/report_why.py` (`make why`). Test split of the 25 dog breeds, mean ± std over seeds. Every section tests one possible explanation.

## 1. Pretraining: the same architecture without pretrained weights

> **Lecture reference:** Transfer learning instead of training from scratch and the rule of thumb "at least 1000 images per class" (lecture 02, we have about 90); ViTs need a lot of data, CNNs have an inductive bias (lectures 02/03).

| Architecture | with pretraining (station 1) | without pretraining | Difference | Macro-F1 without | Seeds |
|---|---|---|---|---|---|
| ViT-B/16 | 95.39 ± 0.39 | 11.18 ± 2.61 | +84.2 pp | 9.79 ± 2.83 | 3 |
| ResNet-50 | 94.22 ± 0.85 | 31.07 ± 0.41 | +63.2 pp | 29.79 ± 0.30 | 3 |

Same data, splits and evaluation; without pretraining 30 instead of 10 epochs and a larger learning rate (`configs/why/`), so that the training has a fair chance.

## 2. Prior knowledge: 22 of the 25 breeds are ImageNet-1k classes

> **Lecture reference:** The choice of transfer method depends on the *similarity to the original dataset* (lecture 02); this similarity is measured here. Fine-tuning table for small datasets: "train only the head" (lecture 03).

Only American Bulldog, Havanese, Shiba Inu are missing in ImageNet-1k (Russakovsky et al. 2015). The checkpoints of station 1 are trained on ImageNet-1k, so they have already learned these breeds as classes.

| Model (original head, no training) | Breeds | Test images | Acc 22 breeds (%) | Top-1 of 1000 (%) | Top-5 of 1000 (%) |
|---|---|---|---|---|---|
| ViT-B/16 | 22 | 2186 | 96.20 | 88.29 | 98.86 |
| ResNet-50 | 22 | 2186 | 96.75 | 89.39 | 98.72 |
| ConvNeXt-T | 22 | 2186 | 96.52 | 90.30 | 99.27 |

For comparison on the same 22 breeds: the trained `ms1_vit_b16_lora_r4` reaches 95.88 % (25 classes to choose from, so rather harder than the 22-class choice of the ImageNet head).

F1 per breed group (station runs, mean over seeds):

| Model | F1 in ImageNet (22) | F1 not in ImageNet (3) | individually (%) |
|---|---|---|---|
| ViT linear probing | 96.2 | 93.8 | American Bulldog 86, Havanese 97, Shiba Inu 99 |
| ViT LoRA r=8 | 96.3 | 94.6 | American Bulldog 87, Havanese 97, Shiba Inu 99 |
| ViT full fine-tuning | 95.5 | 93.0 | American Bulldog 83, Havanese 97, Shiba Inu 99 |
| ResNet-50 | 94.1 | 92.4 | American Bulldog 86, Havanese 95, Shiba Inu 96 |
| ConvNeXt-T | 94.8 | 93.3 | American Bulldog 86, Havanese 96, Shiba Inu 98 |
| DeiT-Ti (no KD) | 90.2 | 87.1 | American Bulldog 77, Havanese 90, Shiba Inu 94 |
| CLIP ViT-L/14 zero-shot | 96.0 | 96.0 | American Bulldog 89, Havanese 98, Shiba Inu 100 |

## 3. Leakage: near duplicates between test and training

> **Lecture reference:** "High accuracy does not prove that the right thing was learned" (Zhang et al. 2017, lecture 04) and a clean separation of train and test (lecture 02, practical strategies). The search uses image embeddings and similarity like image search and Siamese networks (lecture 05).

Cosine similarity (CLIP ViT-B/16) of every test image to the most similar train/validation image:

| Similarity | Test images | Share |
|---|---|---|
| ≥ 0.9 | 1735 | 69.79 % |
| ≥ 0.95 | 215 | 8.65 % |
| ≥ 0.98 | 21 | 0.84 % |

Best ViT (`ms1_vit_b16_lora_r4`): all test images 96.11 %, without the 215 images ≥ 0.95: 95.77 %.

Of these, same breed as the neighbour: 99 %. Figures: `duplicates.png`, `max_sim_hist.png`.

## 4. Separability: how few images are enough?

> **Lecture reference:** Linear probing / "start with the last layer" (lecture 02, station 1) and embeddings in which similar images lie close together (similarity learning, lecture 05).

| Features (frozen) + linear probe | k=1 | k=2 | k=4 | k=8 | k=16 | all images |
|---|---|---|---|---|---|---|
| ResNet-50 (ImageNet) | 87.41 ± 1.91 | 92.81 ± 1.27 | 94.22 ± 0.76 | 94.58 ± 0.56 | 94.95 ± 0.47 | 96.06 |
| ViT-B/16 (ImageNet) | 84.66 ± 2.63 | 92.83 ± 0.72 | 94.50 ± 0.44 | 94.21 ± 0.50 | 94.85 ± 0.18 | 95.94 |
| CLIP ViT-B/16 | 41.08 ± 1.48 | 59.55 ± 0.76 | 73.32 ± 2.33 | 81.78 ± 1.31 | 88.19 ± 0.92 | - |
| CLIP ViT-L/14 | 57.72 ± 0.56 | 73.05 ± 1.13 | 84.73 ± 1.16 | 90.96 ± 0.35 | 93.55 ± 0.16 | - |

Frozen features (linear probe, all images) against full fine-tuning from station 1:

| Backbone | frozen + linear probe (%) | full fine-tuning (%) | Difference |
|---|---|---|---|
| ViT-B/16 | 95.94 | 95.39 | +0.55 pp |
| ResNet-50 | 96.06 | 94.22 | +1.84 pp |

## 5. Where is the remaining error?

> **Lecture reference:** "Check loss and labels" (lecture 02, practical strategies), look at outliers and labelling bias (lecture 04).

| Subset | Share of test images | Accuracy (%) |
|---|---|---|
| 4 bully breeds (American Bulldog, American Pit Bull Terrier, Staffordshire Bull Terrier, Boxer) | 16 % | 84.88 |
| other breeds | 84 % | 98.19 |

Model: `ms1_vit_b16_lora_r4` (chosen on validation), 3 seeds. Errors within the bully breeds: 59 % of all errors.

Wrong in all seeds: 71 test images. Check the most confident of them (`confident_errors.csv`, `confident_errors.png`) by hand: label errors in the dataset?

## 6. Findings (material for the discussion)

Derived from the numbers; wording and weighting are your job.

- **Pretraining (ViT-B/16):** with ImageNet weights 95.4 %, without 11.2 % (chance 4 %), difference 84.2 pp (paired over seeds, > 2·SE). Most of the accuracy comes from pretraining, not from the about 2,250 training images. As expected, the drop is stronger for the ViT: without the inductive bias of convolution it needs very much data (Dosovitskiy et al. 2021).
- **Pretraining (ResNet-50):** with ImageNet weights 94.2 %, without 31.1 % (chance 4 %), difference 63.2 pp (paired over seeds, > 2·SE). Most of the accuracy comes from pretraining, not from the about 2,250 training images. Without pretraining the CNN benefits from its inductive bias (locality, translation invariance; lectures 02/03).
- **Prior knowledge:** without a single training image, the ImageNet head of ResNet-50 recognises the 22 breeds with 96.8 %; the trained model reaches 95.9 % on the same breeds. So our training does not learn the task from scratch, it adapts an already existing distinction. This puts the high values of station 1 into perspective and explains why linear probing (only a new head) is so good. Fairness: the ImageNet head only chooses between 22 breeds and does not know the difficult American Bulldog.
- **Breeds without an ImageNet class** are only slightly worse, and the gap comes mainly from American Bulldog (easily confused with Pit Bull). The models still recognise Havanese and Shiba Inu well: the features transfer to new, similar classes. Limitation: only 3 breeds.
- **Leakage:** 215 test images (8.6 %) have a very similar training image (≥ 0.95); without them the accuracy changes by -0.34 pp. So the high values are not inflated by duplicates. Look at `duplicates.png`: real duplicates or only similar motifs (same dog, different pose)?
- **Separability:** with frozen ImageNet ViT features, **one** image per breed is enough for 85 %, 16 images for 95 %. In feature space the breeds are already largely linearly separated; the remaining training images add comparatively little. Comparison with CLIP: which pretraining delivers the more separable features?
- **Frozen beats full fine-tuning:** ViT-B/16 95.9 % compared with 95.4 %, ResNet-50 96.1 % compared with 94.2 %. Full fine-tuning on about 2,250 images rather shifts the good ImageNet features than improving them (Kumar et al., ICLR 2022: "Fine-Tuning can Distort Pretrained Features"). This supports the recommendation of lecture 03 to train only the head on small datasets. Limitation: the linear probe is a logistic regression with C chosen on validation, fine-tuning ran 10 epochs with a fixed schedule; only one run per probe.
- **Remaining error:** 16 % of the test images (bully breeds) cause 59 % of all errors; the accuracy there is 84.9 % instead of 98.2 %. These breeds differ mainly in size and proportions, which are hardly visible on a photo without a scale; even the breed standards overlap (American Pit Bull vs. Staffordshire).
- **Label noise?** 71 test images are wrong in every seed, many of them with high confidence. When looking through `confident_errors.png`, count: wrong label, mixed breed, several dogs, dog hardly visible. Part of the remaining error is then not a weakness of the model but an upper limit of the dataset.

**Check the overall picture:** do pretraining (1), prior knowledge (2) and separability (4) together give a coherent explanation, and does (3) rule out leakage? What does this mean for the significance of 96 % on a dataset whose classes occurred in pretraining? On which dataset would the task be really hard (breeds outside ImageNet, few images, a different domain)?

## Files

- `scratch_vs_pretrained.png`, `fewshot_curves.png`, `max_sim_hist.png`, `duplicates.png`, `confident_errors.png`
- `imagenet_head.csv`, `test_max_sim.csv`, `fewshot_backbones.csv`, `confident_errors.csv`
