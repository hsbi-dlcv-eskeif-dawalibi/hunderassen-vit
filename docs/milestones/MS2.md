# Station 2: Compression

**Question:** How much can a Vision Transformer be shrunk with knowledge distillation without losing much accuracy?

## Experimental setup

| Aspect | Choice |
|:--|:--|
| Teacher | best ViT of station 1 by validation accuracy (LoRA r=4); ConvNeXt-T as second, convolutional teacher |
| Students | DeiT-Ti (5.5 M parameters, 15.5× smaller) and DeiT-S (21.7 M, 4× smaller) |
| Loss | `L = α·CE(student, y) + (1−α)·T²·KL(teacher ‖ student)`, main runs with α = 0.5 and T = 4 |
| Evaluation | each student with and without teacher, 3 seeds, paired by seed; selection on the validation split only |

Beyond the main comparison, the study varies α and T, reduces the training data to 25 % and 50 %, and measures
parameters, GFLOPs and latency.

## Results

Test split, mean ± standard deviation over 3 seeds.

| Student | Without distillation (%) | ViT teacher (%) | CNN teacher (%) |
|:--|--:|--:|--:|
| DeiT-S | 92.73 ± 0.36 | 93.31 ± 0.19 | 93.63 ± 0.62 |
| DeiT-Ti | 90.06 ± 0.59 | 90.61 ± 1.00 | 90.53 ± 0.91 |

## Research questions

A gain counts if the mean paired difference exceeds two standard errors (2 SE).

| Question | Hypothesis | Result |
|:--|:--|:--|
| Q1 Does distillation improve the students? | yes, both | confirmed: +0.55 / +0.58 pp, both > 2 SE |
| Q2 Does the gain depend on the student size? | larger for the smaller one | not supported (−0.03 pp) |
| Q3 How close does DeiT-S get to the teacher? | within 3 pp, and faster | partly: −2.80 pp, faster only at batch size 32 |
| Q4 Which temperature is best? | T = 4 | not supported (one seed, 0.03 pp ahead of T = 1) |
| Q5 Which teacher is better? | the CNN teacher | not supported (−0.08 / +0.32 pp) |
| Q6 Does distillation help more with little data? | yes | not supported (25 % of the data: −0.56 ± 1.47 pp) |

## Limitations

One dataset and three seeds; the grid over α and T uses a single seed.

## Further material

[Paper](../../paper/ms2) · [report](../../results/ms2/REPORT.md) · [configurations](../../configs/ms2)
