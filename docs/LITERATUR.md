# Literaturprüfung Paper Station 2

Stand 2026-12-16. Geprüft wurde, ob jede Quelle existiert, ob Autoren, Titel, Venue und Jahr zum Eintrag in
`paper/ms2/main.bib` passen und ob die Aussage, für die sie zitiert wird, in der Quelle steht.
Autorenlisten wurden bei den arXiv-Einträgen maschinell mit arXiv abgeglichen (alle stimmen), Konferenz-DOIs über
Crossref geprüft, die übrigen Seiten direkt aufgerufen (HTTP 200).

| Nr. | Schlüssel | Venue, Jahr | Prüfung (abrufbar unter) |
|---|---|---|---|
| 1 | dosovitskiy2021vit | ICLR 2021 | arXiv 2010.11929 |
| 2 | touvron2021deit | ICML 2021 | arXiv 2012.12877 |
| 3 | hinton2015distilling | NIPS-2014-Workshop, 2015 | arXiv 1503.02531 (Workshop-Paper, im Eintrag so vermerkt) |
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
| 14 | khosla2011dogs | CVPR-Workshop FGVC, 2011 | vision.stanford.edu/aditya86/ImageNetDogs (Workshop-Paper) |
| 15 | wei2022finegrained | TPAMI 44(12), 2022 | doi 10.1109/TPAMI.2021.3126648 · arXiv 2111.06119 |
| 16 | hu2022lora | ICLR 2022 | arXiv 2106.09685 |
| 17 | liu2022convnext | CVPR 2022 | doi 10.1109/CVPR52688.2022.01167 · arXiv 2201.03545 |
| 18 | he2016resnet | CVPR 2016 | doi 10.1109/CVPR.2016.90 · arXiv 1512.03385 |
| 19 | deng2009imagenet | CVPR 2009 | doi 10.1109/CVPR.2009.5206848 |
| 20 | paszke2019pytorch | NeurIPS 2019 | arXiv 1912.01703 |
| 21 | wolf2020transformers | EMNLP 2020 (Demos) | aclanthology.org/2020.emnlp-demos.6 · arXiv 1910.03771 |
| 22 | loshchilov2019adamw | ICLR 2019 | arXiv 1711.05101 |
| 23 | loshchilov2017sgdr | ICLR 2017 | arXiv 1608.03983 |
| 24 | guo2017calibration | ICML 2017 | arXiv 1706.04599 |
| 25 | pedregosa2011sklearn | JMLR 12:2825-2830, 2011 | jmlr.org/papers/v12/pedregosa11a.html |

Hinweise zu den Jahren: LoRA, SGDR und die Wei-Übersicht erschienen zuerst als arXiv-Preprint (2021 bzw. 2016);
im Paper steht das Jahr der Konferenz bzw. des Journals. Die Nummern entsprechen der Reihenfolge der ersten
Zitierung im PDF.

## Aussagen im Text gegen die Quellen

- Beyer et al. (CVPR 2022) destillieren unter anderem auf Pets mit ResNet-Students und sehr langen Plänen
  (bis zu 1 Mio. Epochen auf Flowers102): im Volltext nachgelesen; deshalb „überwiegend ResNet-Students“,
  weil dort auch ein MobileNet-Student vorkommt.
- Die Kalibrierungsaussage in der Diskussion stützt sich auf Müller et al. (weiche Labels verbessern die
  Kalibrierung), nicht auf Hinton et al., die dazu nichts zeigen.
- Alle übrigen Zitate stützen genau die Aussage des Satzes, in dem sie stehen (Kapazitätslücke: Cho,
  Teacher-Assistent: Mirzadeh, Distillation-Token: Touvron, induktive Verzerrung: Dosovitskiy/Touvron u. a.).
- Jede Quelle des Eintrags wird im Text zitiert (25 von 25); es gibt keine undefinierten Zitate.
