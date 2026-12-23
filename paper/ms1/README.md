# Station 1 paper: Adaptation

LaTeX sources of the written report on station 1. It compares linear probing, LoRA and full fine-tuning of
ViT-B/16 with two pretrained CNNs on the 25 dog breeds of Oxford-IIIT Pet. The paper is written in German; this
overview is in English.

## Contents

| File | Content |
|:--|:--|
| `main.tex` | title, authors and document structure |
| `sec/0_abstract.tex` | abstract |
| `sec/1_intro.tex` | motivation and contributions |
| `sec/2_related.tex` | related work |
| `sec/3_method.tex` | dataset, models and adaptation methods |
| `sec/4_results.tex` | results |
| `sec/5_discussion.tex` | discussion and limitations |
| `sec/X_appendix.tex` | supplementary material |
| `main.bib` | references |

## Data basis

Tables and figures are taken directly from the experiment outputs in [`results/ms1/`](../../results/ms1) and
[`results/data_quality/`](../../results/data_quality). The numbers in the text come from the
[station 1 report](../../results/ms1/REPORT.md).

## Template

The layout follows the [CVPR 2026 Author Kit](https://github.com/cvpr-org/author-kit/releases/tag/CVPR2026-v1(latex)):
`cvpr.sty`, `ieeenat_fullname.bst` and `preamble.tex` come from the kit, and `ieeenat_fullname_unsrt.bst` is a
copy of its bibliography style that numbers references in citation order.

Summary of the station: [MS1.md](../../docs/milestones/MS1.md).
