# Station 2 „Compression" (Paper-Gliederung)

**Leitfrage (Folie 19):** Wie stark lässt sich ein ViT mit Knowledge Distillation verkleinern, ohne viel
Genauigkeit zu verlieren?
**Titel:** *Wie klein kann ein Vision Transformer für Hunderassen werden? Knowledge Distillation in DeiT-Ti und DeiT-S*
**Format:** CVPR-Template, max. 6 Seiten (ohne Referenzen und Anhang) · **Sprache:** Deutsch ·
**Autoren:** Wael Eskeif, Mohammad Tarek Dawalibi

> **LaTeX:** [`paper/ms2/`](../../paper/ms2), bauen mit `make paper-ms2` (zeichnet vorher die deutschen
> Abbildungen mit `scripts/paper_figures_ms2.py`). **Alles ausführen:** `make station2`.
> **Zahlen** nur aus `results/ms2/REPORT.md` (bzw. `tables.tex`) und den Läufen `runs/ms2_*`.

---

## Aufgabe laut Modul → wo im Paper

| Anforderung (Station 2) | Umsetzung | Abschnitt |
|---|---|---|
| Modell aus Station 1 als Teacher | bester ViT nach **Validation**: LoRA r=4 (`results/ms1/best_models.json`); zusätzlich bestes CNN (ConvNeXt-T) | 3.2 |
| Deutlich kleinerer ViT als Student | DeiT-Ti (5,5 M, 15,5× kleiner), DeiT-S (21,7 M, 4× kleiner) | 3.2, Tab. 1 |
| Student mit und ohne Distillation trainieren | `configs/ms2/deit_*.yaml` und `deit_*_distilled.yaml`, 3 Seeds, gepaart nach Seed | 3.3, 4 |
| Mit Station 1 vergleichen | Station-1-Methoden in Abb. 1, ConvNeXt-T in der Kostendiskussion | 4, 5 |
| Ergebnisse diskutieren | Q1–Q6 mit Urteil (Tab. 3), Auswertung je Rasse (Abb. 4, 5) | 5 |

## Forschungsfragen (Q1–Q6)

| Frage | Hypothese | Ergebnis |
|---|---|---|
| Q1 Verbessert Distillation die Students? | ja, beide | bestätigt: +0,55 / +0,58 pp, beide > 2 SE |
| Q2 Hängt der Gewinn von der Student-Größe ab? | beim kleineren größer | nicht gestützt (−0,03 pp) |
| Q3 Wie nah kommt DeiT-S an den Teacher? | < 3 pp, schneller | teils: −2,80 pp, schneller nur bei Batchgröße 32 |
| Q4 Welche Temperatur ist am besten? | T = 4 | nicht gestützt (ein Seed, 0,03 pp vor T = 1) |
| Q5 Welcher Teacher ist besser? | CNN-Teacher | nicht gestützt (−0,08 / +0,32 pp) |
| Q6 Hilft Distillation bei wenigen Daten mehr? | ja | nicht gestützt (25 %: −0,56 ± 1,47 pp) |

## Experimente

| Befehl | Läufe | Inhalt |
|---|---|---|
| `make ms2` | 12 | DeiT-Ti und DeiT-S, ohne und mit ViT-Teacher, je 3 Seeds |
| `make ms2-cnn-teacher` | 6 | dieselben Students mit ConvNeXt-T als Teacher |
| `make ms2-kd-sweep` | 8 | α ∈ {0,1; 0,5; 0,9} × T ∈ {1, 4, 8}, DeiT-Ti, Seed 1 (Zelle α = 0,5, T = 4 ist der Hauptlauf) |
| `make ms2-data` | 12 | DeiT-Ti mit 25 / 50 % der Trainingsbilder, ohne und mit Teacher |
| `make ms2-benchmark` | – | Parameter, GFLOPs, Latenz (Batchgröße 1 und 32) |
| `make report-ms2` | – | `results/ms2/REPORT.md` mit gepaarten Gewinnen, Auswertung je Bild (§ 7.1–7.4) |

## Checkliste vor Abgabe

- [x] alle 39 Läufe fertig, `results/ms2/REPORT.md` erzeugt
- [x] Aufbau und Seitenzahl nach Folie 16, Haupttext max. 6 Seiten im CVPR-Template
- [x] mind. 5 wissenschaftliche Quellen, Datensatz als Quelle, Vorarbeit genannt
- [x] Teacher nur auf Validation gewählt, alle Zahlen als Mittelwert ± Std über 3 Seeds
- [x] Diskussion beantwortet „Was bedeutet das?“ und bezieht sich auf den Datensatz (Rassen)
- [x] jede Abbildung mit Achsenbeschriftung und Bildunterschrift, Bildnachweis bei Fotos
- [x] Quellcode dokumentiert und getestet (`make test`, `make lint`), keine Modelle/Bilder im Repo
- [x] Git-Tag `ms2` gesetzt, Link im Paper
- [ ] KI-Erklärung (Anhang B) im Team abgestimmt
