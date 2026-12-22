# Paper station 1 (CVPR 2026 Author Kit)

The paper itself (`main.tex`, `sec/*.tex`) is submitted coursework written in German; this note is in English.

`cvpr.sty`, `ieeenat_fullname.bst` and `preamble.tex` are taken unchanged from the Author Kit
[CVPR2026-v1(latex)](https://github.com/cvpr-org/author-kit/releases/tag/CVPR2026-v1(latex)),
identical to the version in the project folder `author-kit-CVPR2026-v1-latex-`.
`ieeenat_fullname_unsrt.bst` is a copy of the kit style without sorting: references are numbered in the
order of their first citation.

```bash
make paper          # -> paper/ms1/main.pdf (or: cd paper/ms1 && latexmk -pdf main.tex)
```

## Structure (slide 16, at most 6 pages without references and appendix)

| File | Section | Length |
|---|---|---|
| `sec/0_abstract.tex` | abstract | 100–150 words |
| `sec/1_intro.tex` | introduction with concrete contributions | ½–¾ page |
| `sec/2_related.tex` | related work, at least 5 references | ¾–1 page |
| `sec/3_method.tex` | method: dataset, models, parameters | 1–1½ pages |
| `sec/4_results.tex` | results | 1–1½ pages |
| `sec/5_discussion.tex` | discussion | 1–1½ pages |
| `main.bib` | references (do not count) | |
| `sec/X_appendix.tex` | appendix in the kit's supplementary format (does not count) | |

## Including results automatically

After `make station1` the following are included without copying anything:
`results/ms1/tables.tex` (rows of the method table), `results/ms1/efficiency.png`,
`results/data_quality/examples.png` and `class_counts.png`. If a file is missing, a red TODO appears instead.
Further figures with `\resultfigure{<path under results/>}{<width>}{<TODO text>}`.
All numbers in the text come from `results/ms1/REPORT.md`.

## Rules from the Author Kit (`sec/2_formatting.tex`, `sec/1_intro.tex`)

- Table captions **above** the table, figure captions **below** the figure.
- References with `\cref{...}` (at the start of a sentence `\Cref{...}`), labels `sec:`, `tab:`, `fig:`, `eq:`.
- Number all equations (`equation` with `\label`).
- `\eg`, `\ie`, `\etal` instead of "e.g.", "et al."; `\etal` only from three authors on.
- Avoid footnotes where possible; figures with `\centering` and width as a multiple of `\linewidth`.
- Figures must also be readable in grayscale: not only colour, but markers/line styles (the plots of
  `scripts/report_ms1.py` do this).
- Final version: `\usepackage{cvpr}` (no ruler, no page numbers). For drafts with page numbers use
  `\usepackage[pagenumbers]{cvpr}`.
- Replace every `\TODO{...}` before submission; to check, enable
  `\renewcommand{\TODO}[1]{}` in `preamble.tex` and make sure nothing is missing.
- The kit requires English for CVPR; according to the lecturer, German or English is allowed.
