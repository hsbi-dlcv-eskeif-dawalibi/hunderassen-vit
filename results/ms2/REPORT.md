# Station 2 "Compression": report

39 runs. Values: test split of the 25 dog breeds, mean ± std over seeds.

## 1. Teacher from station 1 (chosen automatically)

Selection by **validation** accuracy (mean over seeds); the test set remains untouched.

- **ViT teacher:** `ms1_vit_b16_lora_r4` (Validation 97.87 %, Test 96.11 %)
- **CNN teacher:** `ms1_convnext_t` (Validation 97.47 %, Test 94.78 %)

| Rank | Station 1 ViT method | Validation acc (%) | Seeds |
|---|---|---|---|
| 1 | `ms1_vit_b16_lora_r4` | 97.87 | 3 |
| 2 | `ms1_vit_b16_lora_r8_all` | 97.87 | 3 |
| 3 | `ms1_vit_b16_lora_r16` | 97.73 | 3 |
| 4 | `ms1_vit_b16_lora_r8` | 97.73 | 3 |
| 5 | `ms1_vit_b16_head` | 97.07 | 3 |
| 6 | `ms1_vit_b16` | 96.80 | 3 |

## 2. Main table: students with and without distillation

| Model | Acc (%) | Macro-F1 (%) | ECE | Parameters (M) | Acc relative to ViT teacher | Compression vs. ViT teacher |
|---|---|---|---|---|---|---|
| **Teacher CNN** (`ms1_convnext_t`) | 94.78 ± 0.46 | 94.63 ± 0.46 | 0.017 ± 0.003 | 27.8 | 98.6 % | 3.1× |
| **Teacher ViT** (`ms1_vit_b16_lora_r4`) | 96.11 ± 0.21 | 96.00 ± 0.21 | 0.011 ± 0.002 | 86.0 | 100.0 % | 1.0× |
| DeiT-Ti (no KD) | 90.06 ± 0.59 | 89.85 ± 0.62 | 0.032 ± 0.005 | 5.5 | 93.7 % | 15.5× |
| DeiT-Ti + KD (ViT teacher) | 90.61 ± 1.00 | 90.47 ± 0.90 | 0.026 ± 0.004 | 5.5 | 94.3 % | 15.5× |
| DeiT-Ti + KD (CNN teacher) | 90.53 ± 0.91 | 90.31 ± 0.86 | 0.034 ± 0.007 | 5.5 | 94.2 % | 15.5× |
| DeiT-S (no KD) | 92.73 ± 0.36 | 92.63 ± 0.34 | 0.031 ± 0.005 | 21.7 | 96.5 % | 4.0× |
| DeiT-S + KD (ViT teacher) | 93.31 ± 0.19 | 93.15 ± 0.26 | 0.021 ± 0.003 | 21.7 | 97.1 % | 4.0× |
| DeiT-S + KD (CNN teacher) | 93.63 ± 0.62 | 93.52 ± 0.58 | 0.025 ± 0.009 | 21.7 | 97.4 % | 4.0× |

Parameters of the teachers during training (LoRA adapters included); after merging, the ViT teacher has 85.8 M (section 6).

### Comparison with station 1 (all adaptation methods, same test split)

| Station 1 method | Acc (%) | Macro-F1 (%) | Parameters at deployment (M) | trainable (M) |
|---|---|---|---|---|
| `ms1_vit_b16_lora_r8` | 96.21 ± 0.24 | 96.12 ± 0.25 | 86.1 | 0.314 |
| `ms1_vit_b16_lora_r4` | 96.11 ± 0.21 | 96.00 ± 0.21 | 86.0 | 0.167 |
| `ms1_vit_b16_head` | 96.03 ± 0.12 | 95.92 ± 0.13 | 85.8 | 0.019 |
| `ms1_vit_b16_lora_r16` | 95.96 ± 0.15 | 95.86 ± 0.16 | 86.4 | 0.609 |
| `ms1_vit_b16_lora_r8_all` | 95.82 ± 0.18 | 95.69 ± 0.19 | 87.1 | 1.346 |
| `ms1_vit_b16` | 95.39 ± 0.39 | 95.24 ± 0.42 | 85.8 | 85.818 |
| `ms1_convnext_t` | 94.78 ± 0.46 | 94.63 ± 0.46 | 27.8 | 27.839 |
| `ms1_resnet50` | 94.22 ± 0.85 | 93.92 ± 0.99 | 23.6 | 23.559 |

Parameters during training; LoRA adapters are merged afterwards, at deployment every ViT-B method has 85.8 M.

## 3. Gain from distillation (paired by seed)

- **DeiT-Ti, ViT teacher:** +0.55 ± 0.41 pp, n=3 (> 2·SE)
- **DeiT-Ti, CNN teacher:** +0.47 ± 0.72 pp, n=3 (within the noise)
- **DeiT-S, ViT teacher:** +0.58 ± 0.36 pp, n=3 (> 2·SE)
- **DeiT-S, CNN teacher:** +0.90 ± 0.94 pp, n=3 (within the noise)

"> 2·SE": mean difference larger than two standard errors of the paired differences.

## 4. Distillation parameters α × T (DeiT-Ti, ViT teacher, seed 1)

Test accuracy in % (without KD: 90.19 %):

| α \ T | T=1 | T=4 | T=8 |
|---|---|---|---|
| α=0.1 | 90.87 | 89.18 | 89.86 |
| α=0.5 | 91.31 | 90.91 | 90.87 |
| α=0.9 | 89.26 | 91.43 | 90.23 |

## 5. Amount of data: does distillation help more with little data? (DeiT-Ti)

| Training data | Images | without KD (%) | with KD (%) | Gain |
|---|---|---|---|---|
| 25 % | 550 | 85.85 ± 0.78 | 85.29 ± 2.15 | −0.56 ± 1.47 pp, n=3 (within the noise) |
| 50 % | 1121 | 88.62 ± 0.88 | 89.33 ± 0.62 | +0.71 ± 0.41 pp, n=3 (> 2·SE) |
| 100 % | 2242 | 90.06 ± 0.59 | 90.61 ± 1.00 | +0.55 ± 0.41 pp, n=3 (> 2·SE) |

## 6. Cost: parameters, GFLOPs, latency (batch 1 and 32)

| Model | Parameters (M) | GFLOPs | Latency BS 1 (ms) | Latency BS 32 (ms) |
|---|---|---|---|---|
| Teacher ViT | 85.8 | 35.13 | 3.38 | 25.36 |
| Teacher CNN | 27.8 | 8.91 | 2.50 | 9.54 |
| DeiT-S | 21.7 | 9.20 | 3.44 | 7.82 |
| DeiT-Ti | 5.5 | 2.51 | 3.16 | 3.78 |

## 7. Which breeds gain from distillation? (DeiT-Ti)

Largest gains: Pomeranian (+3.8 pp), Staffordshire Bull Terrier (+2.7 pp), English Setter (+2.3 pp), Shiba Inu (+2.2 pp), Keeshond (+2.1 pp)

Largest losses: German Shorthaired (-2.9 pp), Miniature Pinscher (-1.1 pp), Wheaten Terrier (-0.9 pp), Boxer (-0.8 pp), Havanese (-0.8 pp)

### 7.1 Does the student inherit the teacher's errors? (paired per seed)

Share of the ViT teacher's errors that the student repeats with the same wrong breed (%, per seed).

| Student | without distillation | with ViT teacher | Change (paired) |
|---|---|---|---|
| DeiT-Ti | 52.0, 42.9, 43.6 | 60.2, 49.5, 48.5 | +6.6 ± 1.6 pp (> 2·SE) |
| DeiT-S | 50.0, 59.3, 53.5 | 69.4, 57.1, 52.5 | +5.4 ± 12.1 pp (within the noise) |

### 7.2 Where does the gain come from? Errors on the bully breeds and on the other 21 breeds (per seed)

| Model | Errors bully breeds | Errors other breeds |
|---|---|---|
| DeiT-Ti without distillation | 89, 112, 111 | 155, 151, 123 |
| DeiT-Ti with ViT teacher | 100, 121, 95 | 126, 140, 118 |
| DeiT-S without distillation | 91, 101, 88 | 89, 89, 84 |
| DeiT-S with ViT teacher | 81, 101, 100 | 80, 69, 68 |

### 7.3 Confusions among the bully breeds (sum over the seeds, share per true breed in %)

**ViT teacher**

| true \ predicted | American Pit Bull Terrier | Staffordshire Bull Terrier | American Bulldog | Boxer | other |
|---|---|---|---|---|---|
| American Pit Bull Terrier | 69.3 | 20.7 | 8.0 | 2.0 | 0.0 |
| Staffordshire Bull Terrier | 10.1 | 81.6 | 6.0 | 1.1 | 1.1 |
| American Bulldog | 1.3 | 0.3 | 94.3 | 3.3 | 0.7 |
| Boxer | 0.0 | 1.0 | 5.1 | 93.9 | 0.0 |

**DeiT-S without KD**

| true \ predicted | American Pit Bull Terrier | Staffordshire Bull Terrier | American Bulldog | Boxer | other |
|---|---|---|---|---|---|
| American Pit Bull Terrier | 64.0 | 22.3 | 11.7 | 0.3 | 1.7 |
| Staffordshire Bull Terrier | 16.1 | 66.3 | 11.6 | 2.6 | 3.4 |
| American Bulldog | 3.7 | 8.7 | 84.0 | 2.0 | 1.7 |
| Boxer | 0.3 | 1.7 | 8.1 | 88.6 | 1.3 |

**DeiT-S with KD**

| true \ predicted | American Pit Bull Terrier | Staffordshire Bull Terrier | American Bulldog | Boxer | other |
|---|---|---|---|---|---|
| American Pit Bull Terrier | 57.3 | 29.0 | 10.7 | 1.0 | 2.0 |
| Staffordshire Bull Terrier | 11.6 | 73.0 | 9.7 | 4.1 | 1.5 |
| American Bulldog | 7.0 | 5.7 | 82.3 | 2.0 | 3.0 |
| Boxer | 0.7 | 2.0 | 6.7 | 90.2 | 0.3 |

### 7.4 Calibration: ECE without and with distillation (paired per seed)

| Condition | ECE without KD | ECE with KD | Change |
|---|---|---|---|
| DeiT-Ti with ViT teacher | 0.026, 0.031, 0.037 | 0.027, 0.022, 0.029 | -0.0054 (within the noise) |
| DeiT-Ti with CNN teacher | 0.026, 0.031, 0.037 | 0.038, 0.026, 0.037 | +0.0022 (within the noise) |
| DeiT-S with ViT teacher | 0.034, 0.032, 0.025 | 0.024, 0.017, 0.021 | -0.0098 (> 2·SE) |
| DeiT-S with CNN teacher | 0.034, 0.032, 0.025 | 0.032, 0.014, 0.028 | -0.0056 (within the noise) |


## 8. Hypotheses (checked automatically)

- **Q1** Distillation improves both students: DeiT-Ti confirmed, DeiT-S confirmed.
- **Q2** Gain larger for the smaller student: indistinguishable (difference -0.03 pp, within the noise) (DeiT-Ti +0.55 vs. DeiT-S +0.58 pp).
- **Q3** DeiT-S + KD less than 3 pp below the teacher: yes (gap 2.80 pp with 4.0× fewer parameters).
- **Q4** A medium temperature is best: the best temperature on average over α is T = 4 (not confirmed, gap to the second-best temperature smaller than the spread across seeds; single seed).
- **Q5** CNN teacher better than ViT teacher (DeiT-Ti): CNN minus ViT −0.08 ± 0.92 pp, n=3 (within the noise) (gain CNN +0.47 pp, ViT +0.55 pp).
- **Q5** CNN teacher better than ViT teacher (DeiT-S): CNN minus ViT +0.32 ± 0.58 pp, n=3 (within the noise) (gain CNN +0.90 pp, ViT +0.58 pp).
- **Q6** Distillation helps more with 25 % of the data than with 100 %: indistinguishable (difference -1.11 pp, within the noise) (25 %: -0.56 pp, 100 %: +0.55 pp).
- **Q6** Distillation helps more with 50 % of the data than with 100 %: indistinguishable (difference +0.16 pp, within the noise) (50 %: +0.71 pp, 100 %: +0.55 pp).

## 9. Findings and possible explanations (material for the discussion)

Derived from the results. Every line names the finding, a possible reason with source and what you should check or justify in the paper. Wording and weighing are your job.

- **DeiT-Ti: distillation helps (+0.55 pp, > 2·SE).** Possible explanation: the soft teacher distributions contain similarities between breeds ("dark knowledge", Hinton et al. 2015) that hard labels do not have. Check: are the breeds with the largest gain visually similar to other breeds (confusions in station 1)?
- **DeiT-S: distillation helps (+0.58 pp, > 2·SE).** Possible explanation: the soft teacher distributions contain similarities between breeds ("dark knowledge", Hinton et al. 2015) that hard labels do not have. Check: are the breeds with the largest gain visually similar to other breeds (confusions in station 1)?
- **Student size:** both students gain equally (DeiT-Ti +0.55 pp, DeiT-S +0.58 pp). Context: the expected dependence on the capacity gap (Cho & Hariharan 2019; Mirzadeh et al. 2020) does not show here; possible reasons: short runs, both students are ImageNet-pretrained.
- **CNN and ViT teacher are indistinguishable** (DeiT-Ti: indistinguishable (difference -0.08 pp, within the noise); DeiT-S: indistinguishable (difference +0.32 pp, within the noise); teacher accuracy ViT 96.1 %, CNN 94.8 %). The DeiT claim (Touvron et al. 2021) that a CNN teacher passes its inductive bias on to the ViT cannot be confirmed here. Possible reasons: our students are already ImageNet-pretrained (in DeiT they learned from scratch), and at most 15 epochs with early stopping are short for distillation (Beyer et al. 2022). An honest null result.
- **Temperature/α:** the differences in the sweep are smaller than the spread across seeds of DeiT-Ti (best T on average: 4). Honest statement: on this dataset distillation is robust to α and T; a recommendation would need several seeds per cell.
- **Amount of data:** gain from KD with 25 % of the images -0.56 pp, with 100 % +0.55 pp. With little data the gain is not reliably different. Interpretation: the spread across seeds with little data is large; the expected effect (the teacher replaces missing data) cannot be shown here, an honest null result.
- **Is the compression worth it?** DeiT-S + KD reaches 97 % of the teacher accuracy with 4.0× fewer parameters. Weigh this against the latencies in section 6: for which use (e.g. a mobile device) is this enough?
- **Latency hardly drops** (DeiT-S 3.44 ms vs. teacher 3.38 ms, batch 1), although GFLOPs drop many times over: at batch 1 on the GPU the overhead per layer dominates, and DeiT-S has as many blocks (12) as ViT-B. The advantage shows on CPU/mobile devices or in throughput with large batches; mention it in the paper.
- **Breeds:** KD gains mainly for Pomeranian, Staffordshire Bull Terrier, English Setter, losses for German Shorthaired, Miniature Pinscher, Wheaten Terrier. Justify with example images (similarity to other breeds, image quality, number of training images).

**Questions the discussion should answer:** Why does distillation help here (or not)? Is the effect larger than the spread across seeds? What does this mean for using small models? Which limitations does the experiment have (one dataset, short runs, logit distillation only)?

## Files

- `accuracy_vs_params.png`: core figure (size vs. accuracy, arrow = effect of distillation)
- `kd_gain.png`: gain from distillation per student and teacher
- `kd_sweep.png`, `data_efficiency.png`, `speed_accuracy.png`, `per_breed_kd_gain.png`, `validation_curves.png`
- `tables.tex`: rows of the main table for the paper (German), `runs.csv`: all runs
