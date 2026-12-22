# Station 1 - Results report

Generated automatically by `scripts/report_ms1.py`. All values: test split, mean ± standard deviation
over the seeds. Selection of the best checkpoint and the best method on validation only.

## 1. Adaptation methods (core of station 1)

| Method | Seeds | Test acc (%) | Macro-F1 (%) | Val acc (%) | Trainable parameters | Training time (min) | Best epoch | ECE |
|---|---|---|---|---|---|---|---|---|
| ViT linear probing | 3 | 96.03 ± 0.12 | 95.92 ± 0.13 | 97.07 ± 0.23 | 0.019 M (0.02 %) | 0.3 ± 0.1 | 3.7 ± 1.2 | 0.012 ± 0.005 |
| ViT LoRA r=4 | 3 | 96.11 ± 0.21 | 96.00 ± 0.21 | 97.87 ± 0.83 | 0.167 M (0.19 %) | 0.5 ± 0.1 | 6.7 ± 2.1 | 0.011 ± 0.002 |
| ViT LoRA r=8 | 3 | 96.21 ± 0.24 | 96.12 ± 0.25 | 97.73 ± 0.83 | 0.314 M (0.36 %) | 0.5 ± 0.2 | 5.3 ± 2.9 | 0.017 ± 0.002 |
| ViT LoRA r=16 | 3 | 95.96 ± 0.15 | 95.86 ± 0.16 | 97.73 ± 0.46 | 0.609 M (0.70 %) | 0.6 ± 0.1 | 6.7 ± 1.5 | 0.019 ± 0.004 |
| ViT LoRA r=8 (all layers) | 3 | 95.82 ± 0.18 | 95.69 ± 0.19 | 97.87 ± 0.83 | 1.346 M (1.54 %) | 0.6 ± 0.2 | 5.7 ± 3.1 | 0.019 ± 0.008 |
| ViT full fine-tuning | 3 | 95.39 ± 0.39 | 95.24 ± 0.42 | 96.80 ± 0.40 | 85.818 M (100.00 %) | 0.7 ± 0.1 | 6.3 ± 1.2 | 0.014 ± 0.001 |
| ResNet-50 (CNN) | 3 | 94.22 ± 0.85 | 93.92 ± 0.99 | 97.47 ± 0.46 | 23.559 M (100.00 %) | 0.5 ± 0.1 | 5.0 ± 1.0 | 0.032 ± 0.011 |
| ConvNeXt-T (CNN) | 3 | 94.78 ± 0.46 | 94.63 ± 0.46 | 97.47 ± 0.46 | 27.839 M (100.00 %) | 1.0 ± 0.1 | 6.0 ± 1.0 | 0.017 ± 0.003 |

**Ranking by test accuracy:** ViT LoRA r=8 > ViT LoRA r=4 > ViT linear probing > ViT LoRA r=16 > ViT LoRA r=8 (all layers) > ViT full fine-tuning > ConvNeXt-T (CNN) > ResNet-50 (CNN)

- Best method: **ViT LoRA r=8** (96.21 ± 0.24 %), worst: **ResNet-50 (CNN)** (94.22 ± 0.85 %).
- Best method on validation (teacher for station 2): **ViT LoRA r=4**.
- Gaps to the best ViT method compared with the spread across seeds (only interpret larger gaps):
  - ViT linear probing: −0.17 pp (spread ±0.24) → within the spread
  - ViT LoRA r=4: −0.09 pp (spread ±0.24) → within the spread
  - ViT LoRA r=16: −0.24 pp (spread ±0.24) → within the spread
  - ViT LoRA r=8 (all layers): −0.39 pp (spread ±0.24) → within the spread
  - ViT full fine-tuning: −0.82 pp (spread ±0.39) → larger than the spread

## 2. LoRA with different parameters

| Variant | Rank | alpha | Target layers | Test acc (%) | Trainable |
|---|---|---|---|---|---|
| ViT LoRA r=4 | 4 | 8 | qv | 96.11 ± 0.21 | 0.167 M (0.19 %) |
| ViT LoRA r=8 | 8 | 16 | qv | 96.21 ± 0.24 | 0.314 M (0.36 %) |
| ViT LoRA r=16 | 16 | 32 | qv | 95.96 ± 0.15 | 0.609 M (0.70 %) |
| ViT LoRA r=8 (all layers) | 8 | 16 | all | 95.82 ± 0.18 | 1.346 M (1.54 %) |

## 3. Augmentation

| Run | Test acc (%) | Macro-F1 (%) | Val acc (%) |
|---|---|---|---|
| ViT LoRA r=8 [aug light] | 96.21 ± 0.24 | 96.12 ± 0.25 | 97.73 ± 0.83 |
| ViT LoRA r=8 [aug none] | 95.99 ± 0.16 | 95.88 ± 0.18 | 97.07 ± 0.61 |
| ViT LoRA r=8 [aug strong] | 95.91 ± 0.36 | 95.79 ± 0.36 | 96.80 ± 1.06 |

## 4. Inference cost

| Method | GFLOPs | Latency (ms, batch 1) |
|---|---|---|
| ViT linear probing | 35.13 ± 0.00 | 3.7 ± 0.0 |
| ViT LoRA r=4 | 35.13 ± 0.00 | 3.4 ± 0.0 |
| ViT LoRA r=8 | 35.13 ± 0.00 | 3.6 ± 0.0 |
| ViT LoRA r=16 | 35.13 ± 0.00 | 3.6 ± 0.0 |
| ViT LoRA r=8 (all layers) | 35.13 ± 0.00 | 4.6 ± 0.0 |
| ViT full fine-tuning | 35.13 ± 0.00 | 3.6 ± 0.0 |
| ResNet-50 (CNN) | 8.17 ± 0.00 | 3.4 ± 0.0 |
| ConvNeXt-T (CNN) | 8.91 ± 0.00 | 2.5 ± 0.0 |

LoRA is merged into the weights after training: same inference cost as the base ViT.

## 5. Error analysis: ViT LoRA r=4

Hardest breeds (F1): American Pit Bull Terrier 77.2 %, Staffordshire Bull Terrier 78.2 %, American Bulldog 88.7 %, Boxer 93.0 %, Miniature Pinscher 94.6 %

Easiest breeds (F1): Scottish Terrier 100.0 %, Leonberger 99.8 %, English Setter 99.8 %, Newfoundland 99.7 %, Keeshond 99.3 %

Most frequent confusions (over all seeds):

| True | Predicted | Count |
|---|---|---|
| American Pit Bull Terrier | Staffordshire Bull Terrier | 62 |
| Staffordshire Bull Terrier | American Pit Bull Terrier | 27 |
| American Pit Bull Terrier | American Bulldog | 24 |
| Staffordshire Bull Terrier | American Bulldog | 16 |
| Miniature Pinscher | Chihuahua | 16 |
| Basset Hound | Beagle | 15 |
| Boxer | American Bulldog | 15 |
| Wheaten Terrier | Havanese | 12 |
| Chihuahua | Miniature Pinscher | 10 |
| American Bulldog | Boxer | 10 |

## 5b. Findings and possible explanations (material for the discussion)

Derived from the results: finding, possible reason with source, what has to be argued in the paper. Wording and weighing are your job.

- **LoRA vs. linear probing:** ViT LoRA r=8 compared with linear probing +0.17 pp (within the seed spread). Possible explanation: linear probing can only reweight the frozen ImageNet features; LoRA additionally adapts the attention and can work out fine breed differences (Hu et al. 2022). If the gap is small, the ImageNet features are already good for dogs (ImageNet contains about 120 dog breeds; cf. Kornblith et al. 2019).
- **LoRA vs. full fine-tuning:** +0.82 pp (larger than the seed spread) with 0.37 % of the trainable parameters. Possible explanation: the required adaptation has a low rank (Hu et al. 2022); full fine-tuning is more likely to overfit on about 2,250 images. Check the learning curves (validation_curves.png).
- **LoRA rank:** r=4: 96.1 % → r=8: 96.2 % → r=16: 96.0 %. If the accuracy hardly rises, a small rank is enough (diminishing returns, hypothesis A3); what matters then is *which* layers are adapted.
- **Target layers:** all linear layers vs. query/value only (r = 8): -0.39 pp (within the seed spread). Hu et al. (2022) adapt only query/value; more layers give more degrees of freedom, but also more parameters.
- **ViT vs. CNN:** best ViT (ViT LoRA r=8) compared with best CNN (ConvNeXt-T (CNN)) +1.42 pp (larger than the seed spread). For context: different pretraining (ViT ImageNet-21k, CNNs ImageNet-1k), the inductive bias of CNNs helps with little data (lecture 03), ConvNeXt adopts design decisions of transformers (Liu et al. 2022).
- **Augmentation:** order light (96.2 %) > none (96.0 %) > strong (95.9 %). Possible explanation: with little data, augmentation acts as regularisation (lecture 01, Steiner et al. 2022); too strong augmentation changes breed features (coat colour, shape) and hurts (lecture 02: "avoid too much augmentation").
- **Errors:** most frequent confusion American Pit Bull Terrier → Staffordshire Bull Terrier (62×). Justify with example images: visually similar breeds, puppies, unusual perspectives?

**Questions the discussion should answer:** Which method is best and why? Is LoRA worth it compared with linear probing and full fine-tuning (accuracy per parameter, training time)? Are the differences larger than the spread across seeds? On which data would a different method win?

## 6. Files

- `efficiency.png`: accuracy vs. trainable parameters (core figure)
- `validation_curves.png`: learning curves of all methods
- `per_breed_f1.png`, `confusions.csv`: error analysis
- `tables.tex`: table rows for `paper/ms1/sec/4_results.tex` (German, for the paper)
- `methods.csv`, `runs.csv`: all numbers
- Data quality: `results/data_quality/README.md`; per run: `runs/<name>/README.md`
