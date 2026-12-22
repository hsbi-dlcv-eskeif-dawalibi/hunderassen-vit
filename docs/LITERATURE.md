# Literature check of the station 2 paper

As of 2026-12-16. For every reference it was checked that it exists, that authors, title, venue and year match the
entry in `paper/ms2/main.bib`, and that the statement it is cited for is found in the source.
For the arXiv entries the author lists were compared automatically with arXiv (all match), conference DOIs were
checked via Crossref, and the remaining pages were accessed directly (HTTP 200). The paper itself is written in German.

| No. | Key | Venue, year | Check (available at) |
|---|---|---|---|
| 1 | dosovitskiy2021vit | ICLR 2021 | arXiv 2010.11929 |
| 2 | touvron2021deit | ICML 2021 | arXiv 2012.12877 |
| 3 | hinton2015distilling | NIPS 2014 workshop, 2015 | arXiv 1503.02531 (workshop paper, noted as such in the entry) |
| 4 | parkhi2012pets | CVPR 2012 | doi 10.1109/CVPR.2012.6248092 · robots.ox.ac.uk/~vgg/data/pets |
| 5 | cho2019efficacy | ICCV 2019 | doi 10.1109/ICCV.2019.00489 · arXiv 1910.01348 |
| 6 | mirzadeh2020teacher | AAAI 2020 | doi 10.1609/aaai.v34i04.5963 · arXiv 1902.03393 |
| 7 | stanton2021does | NeurIPS 2021 | arXiv 2106.05945 |
| 8 | beyer2022knowledge | CVPR 2022 | doi 10.1109/CVPR52688.2022.01065 · arXiv 2106.05237 |
| 9 | romero2015fitnets | ICLR 2015 | arXiv 1412.6550 |
| 10 | muller2019labelsmoothing | NeurIPS 2019 | arXiv 1906.02629 |
| 11 | wu2022tinyvit | ECCV 2022 | doi 10.1007/978-3-031-19803-8_5 · arXiv 2207.10666 |
| 12 | michel2019sixteen | NeurIPS 2019 | arXiv 1905.10650 |
| 13 | jacob2018quantization | CVPR 2018 | doi 10.1109/CVPR.2018.00286 · arXiv 1712.05877 |
| 14 | khosla2011dogs | CVPR workshop FGVC, 2011 | vision.stanford.edu/aditya86/ImageNetDogs (workshop paper) |
| 15 | wei2022finegrained | TPAMI 44(12), 2022 | doi 10.1109/TPAMI.2021.3126648 · arXiv 2111.06119 |
| 16 | hu2022lora | ICLR 2022 | arXiv 2106.09685 |
| 17 | liu2022convnext | CVPR 2022 | doi 10.1109/CVPR52688.2022.01167 · arXiv 2201.03545 |
| 18 | he2016resnet | CVPR 2016 | doi 10.1109/CVPR.2016.90 · arXiv 1512.03385 |
| 19 | deng2009imagenet | CVPR 2009 | doi 10.1109/CVPR.2009.5206848 |
| 20 | paszke2019pytorch | NeurIPS 2019 | arXiv 1912.01703 |
| 21 | wolf2020transformers | EMNLP 2020 (demos) | aclanthology.org/2020.emnlp-demos.6 · arXiv 1910.03771 |
| 22 | loshchilov2019adamw | ICLR 2019 | arXiv 1711.05101 |
| 23 | loshchilov2017sgdr | ICLR 2017 | arXiv 1608.03983 |
| 24 | guo2017calibration | ICML 2017 | arXiv 1706.04599 |
| 25 | pedregosa2011sklearn | JMLR 12:2825-2830, 2011 | jmlr.org/papers/v12/pedregosa11a.html |

Notes on the years: LoRA, SGDR and the Wei survey first appeared as arXiv preprints (2021 and 2016 respectively);
the paper gives the year of the conference or journal. The numbers correspond to the order of first citation
in the PDF.

## Statements in the text against the sources

- Beyer et al. (CVPR 2022) distil, among others, on Pets with ResNet students and very long schedules
  (up to 1 million epochs on Flowers102): verified in the full text; hence the paper's wording
  "überwiegend ResNet-Students" ("mostly ResNet students"), because a MobileNet student also occurs there.
- The calibration statement in the discussion rests on Müller et al. (soft labels improve
  calibration), not on Hinton et al., who show nothing on this.
- All other citations support exactly the statement of the sentence they appear in (capacity gap: Cho,
  teacher assistant: Mirzadeh, distillation token: Touvron, inductive bias: Dosovitskiy/Touvron, among others).
- Every reference of the entry is cited in the text (25 of 25); there are no undefined citations.
