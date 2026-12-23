# Station 2 paper: Compression

LaTeX sources of the written report on station 2. It studies how far the best Vision Transformer of station 1 can
be compressed into DeiT-Ti and DeiT-S by knowledge distillation. The paper is written in German; this overview is
in English.

## Contents

| File | Content |
|:--|:--|
| `main.tex` | title, authors and document structure |
| `sec/0_abstract.tex` | abstract |
| `sec/1_intro.tex` | motivation and contributions |
| `sec/2_related.tex` | related work |
| `sec/3_method.tex` | teacher, students and distillation |
| `sec/4_results.tex` | results |
| `sec/5_discussion.tex` | discussion and limitations |
| `sec/X_appendix.tex` | supplementary material |
| `main.bib` | references |

## Data basis

The main table comes from [`results/ms2/`](../../results/ms2), the German figures from
[`results/paper/ms2/`](../../results/paper/ms2). The numbers in the text come from the
[station 2 report](../../results/ms2/REPORT.md) and the per-image evaluation of the runs.

## Template

The layout follows the [CVPR 2026 Author Kit](https://github.com/cvpr-org/author-kit/releases/tag/CVPR2026-v1(latex)):
`cvpr.sty`, `ieeenat_fullname.bst` and `preamble.tex` come from the kit, and `ieeenat_fullname_unsrt.bst` is a
copy of its bibliography style that numbers references in citation order.

Summary of the station: [MS2.md](../../docs/milestones/MS2.md).
