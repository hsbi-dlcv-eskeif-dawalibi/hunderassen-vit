# Station 1: Adaptation

**Question:** How efficiently can a Vision Transformer pretrained on ImageNet be adapted to a new, fine-grained task?

## Experimental setup

| Aspect | Choice |
|:--|:--|
| Data | 25 dog breeds of Oxford-IIIT Pet, 2,242 training and 2,486 test images |
| Transformer | ViT-B/16, pretrained on ImageNet-21k and ImageNet-1k |
| CNNs | ResNet-50 and ConvNeXt-T, both pretrained |
| Adaptation | linear probing; LoRA with rank 4, 8 and 16 on query/value, and rank 8 on all linear layers; full fine-tuning as reference |
| Training | AdamW with weight decay 0.05, cosine schedule with warm-up, 10 epochs with early stopping, 224 px, light augmentation |
| Evaluation | 3 seeds, selection on the validation split only; accuracy and macro-F1 on the test split |

LoRA adds a low-rank update to a frozen linear layer, `h = Wx + (α/r) B A x`, with `B = 0` at the start. After
training the update is merged into `W`, so inference costs the same as with the base model.

## Results

Test split, mean ± standard deviation over 3 seeds.

| Method | Accuracy (%) | Macro-F1 (%) | Trainable parameters |
|:--|--:|--:|--:|
| ViT-B/16, LoRA r=8 | 96.21 ± 0.24 | 96.12 ± 0.25 | 0.314 M |
| ViT-B/16, LoRA r=4 | 96.11 ± 0.21 | 96.00 ± 0.21 | 0.167 M |
| ViT-B/16, linear probing | 96.03 ± 0.12 | 95.92 ± 0.13 | 0.019 M |
| ViT-B/16, LoRA r=16 | 95.96 ± 0.15 | 95.86 ± 0.16 | 0.609 M |
| ViT-B/16, LoRA r=8, all layers | 95.82 ± 0.18 | 95.69 ± 0.19 | 1.346 M |
| ViT-B/16, full fine-tuning | 95.39 ± 0.39 | 95.24 ± 0.42 | 85.818 M |
| ConvNeXt-T | 94.78 ± 0.46 | 94.63 ± 0.46 | 27.839 M |
| ResNet-50 | 94.22 ± 0.85 | 93.92 ± 0.99 | 23.559 M |

## Findings

- **A small adaptation is enough.** Linear probing and all LoRA variants lie within the spread across seeds of each
  other. A higher rank or more adapted layers do not help.
- **Full fine-tuning is slightly worse.** It trails LoRA r=8 by 0.82 percentage points, more than the spread, while
  training all 85.8 M parameters.
- **ViT ahead of the CNNs.** The best ViT is 1.42 percentage points ahead of ConvNeXt-T. The pretraining differs
  (ImageNet-21k for the ViT, ImageNet-1k for the CNNs), so this is not a comparison of architectures alone.
- **Augmentation has little influence:** light 96.21 %, none 95.99 %, strong 95.91 % (LoRA r=8).
- **Errors concentrate on similar breeds**, above all American Pit Bull Terrier and Staffordshire Bull Terrier.
- **Why the level is so high:** 22 of the 25 breeds are ImageNet classes ([analysis](../../results/why/REPORT.md)).

## Limitations

One dataset, three seeds, and learning rates that were not optimised for every method.

## Further material

[Paper](../../paper/ms1) · [report](../../results/ms1/REPORT.md) · [explanations](../../results/explain/REPORT.md) ·
[data quality](../../results/data_quality/README.md) · [configurations](../../configs/ms1)
