# Station 2 „Compression“: Report

39 Läufe. Werte: Test-Split der 25 Hunderassen, Mittelwert ± Std über Seeds.

## 1. Teacher aus Station 1 (automatisch gewählt)

Auswahl nach **Validierungs**-Accuracy (Mittel über Seeds), das Testset bleibt unberührt.

- **ViT-Teacher:** `ms1_vit_b16_lora_r4` (Validation 97.87 %, Test 96.11 %)
- **CNN-Teacher:** `ms1_convnext_t` (Validation 97.47 %, Test 94.78 %)

| Rang | Station-1-ViT-Methode | Validation-Acc (%) | Seeds |
|---|---|---|---|
| 1 | `ms1_vit_b16_lora_r4` | 97.87 | 3 |
| 2 | `ms1_vit_b16_lora_r8_all` | 97.87 | 3 |
| 3 | `ms1_vit_b16_lora_r16` | 97.73 | 3 |
| 4 | `ms1_vit_b16_lora_r8` | 97.73 | 3 |
| 5 | `ms1_vit_b16_head` | 97.07 | 3 |
| 6 | `ms1_vit_b16` | 96.80 | 3 |

## 2. Haupttabelle: Students mit und ohne Distillation

| Modell | Acc (%) | Macro-F1 (%) | ECE | Parameter (M) | Acc relativ zum ViT-Teacher | Kompression ggü. ViT-Teacher |
|---|---|---|---|---|---|---|
| **Teacher CNN** (`ms1_convnext_t`) | 94.78 ± 0.46 | 94.63 ± 0.46 | 0.017 ± 0.003 | 27.8 | 100 % | 1× |
| **Teacher ViT** (`ms1_vit_b16_lora_r4`) | 96.11 ± 0.21 | 96.00 ± 0.21 | 0.011 ± 0.002 | 86.0 | 100 % | 1× |
| DeiT-Ti (no KD) | 90.06 ± 0.59 | 89.85 ± 0.62 | 0.032 ± 0.005 | 5.5 | 93.7 % | 15.5× |
| DeiT-Ti + KD (ViT teacher) | 90.61 ± 1.00 | 90.47 ± 0.90 | 0.026 ± 0.004 | 5.5 | 94.3 % | 15.5× |
| DeiT-Ti + KD (CNN teacher) | 90.53 ± 0.91 | 90.31 ± 0.86 | 0.034 ± 0.007 | 5.5 | 94.2 % | 15.5× |
| DeiT-S (no KD) | 92.73 ± 0.36 | 92.63 ± 0.34 | 0.031 ± 0.005 | 21.7 | 96.5 % | 4.0× |
| DeiT-S + KD (ViT teacher) | 93.31 ± 0.19 | 93.15 ± 0.26 | 0.021 ± 0.003 | 21.7 | 97.1 % | 4.0× |
| DeiT-S + KD (CNN teacher) | 93.63 ± 0.62 | 93.52 ± 0.58 | 0.025 ± 0.009 | 21.7 | 97.4 % | 4.0× |

Parameter der Teacher während des Trainings (LoRA-Adapter noch nicht eingerechnet); beim Einsatz hat der ViT-Teacher 85,8 M (Abschnitt 6).

### Vergleich mit Station 1 (alle Anpassungsmethoden, gleicher Test-Split)

| Station-1-Methode | Acc (%) | Macro-F1 (%) | Parameter beim Einsatz (M) | trainierbar (M) |
|---|---|---|---|---|
| `ms1_vit_b16_lora_r8` | 96.21 ± 0.24 | 96.12 ± 0.25 | 86.1 | 0.314 |
| `ms1_vit_b16_lora_r4` | 96.11 ± 0.21 | 96.00 ± 0.21 | 86.0 | 0.167 |
| `ms1_vit_b16_head` | 96.03 ± 0.12 | 95.92 ± 0.13 | 85.8 | 0.019 |
| `ms1_vit_b16_lora_r16` | 95.96 ± 0.15 | 95.86 ± 0.16 | 86.4 | 0.609 |
| `ms1_vit_b16_lora_r8_all` | 95.82 ± 0.18 | 95.69 ± 0.19 | 87.1 | 1.346 |
| `ms1_vit_b16` | 95.39 ± 0.39 | 95.24 ± 0.42 | 85.8 | 85.818 |
| `ms1_convnext_t` | 94.78 ± 0.46 | 94.63 ± 0.46 | 27.8 | 27.839 |
| `ms1_resnet50` | 94.22 ± 0.85 | 93.92 ± 0.99 | 23.6 | 23.559 |

Parameter während des Trainings; LoRA-Adapter werden danach gemergt, beim Einsatz hat jede ViT-B-Methode 85,8 M.

## 3. Gewinn durch Distillation (gepaart nach Seed)

- **DeiT-Ti, ViT-Teacher:** +0.55 ± 0.41 pp, n=3 (> 2·SE)
- **DeiT-Ti, CNN-Teacher:** +0.47 ± 0.72 pp, n=3 (im Rauschen)
- **DeiT-S, ViT-Teacher:** +0.58 ± 0.36 pp, n=3 (> 2·SE)
- **DeiT-S, CNN-Teacher:** +0.90 ± 0.94 pp, n=3 (im Rauschen)

„> 2·SE“: mittlere Differenz größer als zwei Standardfehler der gepaarten Differenzen.

## 4. Distillations-Parameter α × T (DeiT-Ti, ViT-Teacher, Seed 1)

Test-Accuracy in % (ohne KD: 90.19 %):

| α \ T | T=1 | T=4 | T=8 |
|---|---|---|---|
| α=0.1 | 90.87 | 89.18 | 89.86 |
| α=0.5 | 91.31 | 90.91 | 90.87 |
| α=0.9 | 89.26 | 91.43 | 90.23 |

## 5. Datenmenge: hilft Distillation bei wenig Daten mehr? (DeiT-Ti)

| Trainingsdaten | Bilder | ohne KD (%) | mit KD (%) | Gewinn |
|---|---|---|---|---|
| 25 % | 550 | 85.85 ± 0.78 | 85.29 ± 2.15 | −0.56 ± 1.47 pp, n=3 (im Rauschen) |
| 50 % | 1121 | 88.62 ± 0.88 | 89.33 ± 0.62 | +0.71 ± 0.41 pp, n=3 (> 2·SE) |
| 100 % | 2242 | 90.06 ± 0.59 | 90.61 ± 1.00 | +0.55 ± 0.41 pp, n=3 (> 2·SE) |

## 6. Kosten: Parameter, GFLOPs, Latenz (Batch 1 und 32)

| Modell | Parameter (M) | GFLOPs | Latenz BS 1 (ms) | Latenz BS 32 (ms) |
|---|---|---|---|---|
| Teacher ViT | 85.8 | 35.13 | 3.38 | 25.36 |
| Teacher CNN | 27.8 | 8.91 | 2.50 | 9.54 |
| DeiT-S | 21.7 | 9.20 | 3.44 | 7.82 |
| DeiT-Ti | 5.5 | 2.51 | 3.16 | 3.78 |

## 7. Welche Rassen gewinnen durch Distillation? (DeiT-Ti)

Größte Gewinne: Pomeranian (+3.8 pp), Staffordshire Bull Terrier (+2.7 pp), English Setter (+2.3 pp), Shiba Inu (+2.2 pp), Keeshond (+2.1 pp)

Größte Verluste: German Shorthaired (-2.9 pp), Miniature Pinscher (-1.1 pp), Wheaten Terrier (-0.9 pp), Boxer (-0.8 pp), Havanese (-0.8 pp)

### 7.1 Übernimmt der Student die Fehler des Teachers? (gepaart je Seed)

Anteil der Fehler des ViT-Teachers, die der Student mit derselben falschen Rasse wiederholt (%, je Seed).

| Student | ohne Distillation | mit ViT-Teacher | Änderung (gepaart) |
|---|---|---|---|
| DeiT-Ti | 52.0, 42.9, 43.6 | 60.2, 49.5, 48.5 | +6.6 ± 1.6 pp (> 2·SE) |
| DeiT-S | 50.0, 59.3, 53.5 | 69.4, 57.1, 52.5 | +5.4 ± 12.1 pp (im Rauschen) |

### 7.2 Wo entsteht der Gewinn? Fehler auf den Bully-Rassen und auf den übrigen 21 Rassen (je Seed)

| Modell | Fehler Bully-Rassen | Fehler übrige Rassen |
|---|---|---|
| DeiT-Ti ohne Distillation | 89, 112, 111 | 155, 151, 123 |
| DeiT-Ti mit ViT-Teacher | 100, 121, 95 | 126, 140, 118 |
| DeiT-S ohne Distillation | 91, 101, 88 | 89, 89, 84 |
| DeiT-S mit ViT-Teacher | 81, 101, 100 | 80, 69, 68 |

### 7.3 Verwechslungen unter den Bully-Rassen (Summe über die Seeds, Anteil je wahrer Rasse in %)

**ViT-Teacher**

| wahr \ vorhergesagt | American Pit Bull Terrier | Staffordshire Bull Terrier | American Bulldog | Boxer | andere |
|---|---|---|---|---|---|
| American Pit Bull Terrier | 69.3 | 20.7 | 8.0 | 2.0 | 0.0 |
| Staffordshire Bull Terrier | 10.1 | 81.6 | 6.0 | 1.1 | 1.1 |
| American Bulldog | 1.3 | 0.3 | 94.3 | 3.3 | 0.7 |
| Boxer | 0.0 | 1.0 | 5.1 | 93.9 | 0.0 |

**DeiT-S ohne KD**

| wahr \ vorhergesagt | American Pit Bull Terrier | Staffordshire Bull Terrier | American Bulldog | Boxer | andere |
|---|---|---|---|---|---|
| American Pit Bull Terrier | 64.0 | 22.3 | 11.7 | 0.3 | 1.7 |
| Staffordshire Bull Terrier | 16.1 | 66.3 | 11.6 | 2.6 | 3.4 |
| American Bulldog | 3.7 | 8.7 | 84.0 | 2.0 | 1.7 |
| Boxer | 0.3 | 1.7 | 8.1 | 88.6 | 1.3 |

**DeiT-S mit KD**

| wahr \ vorhergesagt | American Pit Bull Terrier | Staffordshire Bull Terrier | American Bulldog | Boxer | andere |
|---|---|---|---|---|---|
| American Pit Bull Terrier | 57.3 | 29.0 | 10.7 | 1.0 | 2.0 |
| Staffordshire Bull Terrier | 11.6 | 73.0 | 9.7 | 4.1 | 1.5 |
| American Bulldog | 7.0 | 5.7 | 82.3 | 2.0 | 3.0 |
| Boxer | 0.7 | 2.0 | 6.7 | 90.2 | 0.3 |

### 7.4 Kalibrierung: ECE ohne und mit Distillation (gepaart je Seed)

| Bedingung | ECE ohne KD | ECE mit KD | Änderung |
|---|---|---|---|
| DeiT-Ti mit ViT-Teacher | 0.026, 0.031, 0.037 | 0.027, 0.022, 0.029 | -0.0054 (im Rauschen) |
| DeiT-Ti mit CNN-Teacher | 0.026, 0.031, 0.037 | 0.038, 0.026, 0.037 | +0.0022 (im Rauschen) |
| DeiT-S mit ViT-Teacher | 0.034, 0.032, 0.025 | 0.024, 0.017, 0.021 | -0.0098 (> 2·SE) |
| DeiT-S mit CNN-Teacher | 0.034, 0.032, 0.025 | 0.032, 0.014, 0.028 | -0.0056 (im Rauschen) |


## 8. Hypothesen (automatisch geprüft)

- **Q1** Distillation verbessert beide Students: DeiT-Ti bestätigt, DeiT-S bestätigt.
- **Q2** Gewinn beim kleineren Student größer: nicht unterscheidbar (Differenz -0.03 pp, im Rauschen) (DeiT-Ti +0.55 vs. DeiT-S +0.58 pp).
- **Q3** DeiT-S + KD weniger als 3 pp unter dem Teacher: ja (Abstand 2.80 pp bei 4.0× weniger Parametern).
- **Q4** Mittlere Temperatur am besten: beste Temperatur im Mittel über α ist T = 4 (nicht bestätigt, Abstand zur zweitbesten Temperatur kleiner als die Seed-Streuung; Einzel-Seed).
- **Q5** CNN-Teacher besser als ViT-Teacher (DeiT-Ti): CNN minus ViT −0.08 ± 0.92 pp, n=3 (im Rauschen) (Gewinn CNN +0.47 pp, ViT +0.55 pp).
- **Q5** CNN-Teacher besser als ViT-Teacher (DeiT-S): CNN minus ViT +0.32 ± 0.58 pp, n=3 (im Rauschen) (Gewinn CNN +0.90 pp, ViT +0.58 pp).
- **Q6** Distillation hilft bei 25 % der Daten mehr als bei 100 %: nicht unterscheidbar (Differenz -1.11 pp, im Rauschen) (25 %: -0.56 pp, 100 %: +0.55 pp).
- **Q6** Distillation hilft bei 50 % der Daten mehr als bei 100 %: nicht unterscheidbar (Differenz +0.16 pp, im Rauschen) (50 %: +0.71 pp, 100 %: +0.55 pp).

## 9. Befunde und Erklärungsansätze (Material für die Diskussion)

Aus den Ergebnissen abgeleitet. Jede Zeile nennt den Befund, einen möglichen Grund mit Quelle und was ihr im Paper prüfen bzw. begründen solltet. Formulierung und Abwägung sind eure Aufgabe.

- **DeiT-Ti: Distillation hilft (+0.55 pp, > 2·SE).** Erklärungsansatz: Die weichen Teacher-Verteilungen enthalten Ähnlichkeiten zwischen Rassen („dark knowledge“, Hinton et al. 2015), die harte Labels nicht haben. Prüfen: Sind die Rassen mit dem größten Gewinn visuell ähnlich zu anderen Rassen (Verwechslungen in Station 1)?
- **DeiT-S: Distillation hilft (+0.58 pp, > 2·SE).** Erklärungsansatz: Die weichen Teacher-Verteilungen enthalten Ähnlichkeiten zwischen Rassen („dark knowledge“, Hinton et al. 2015), die harte Labels nicht haben. Prüfen: Sind die Rassen mit dem größten Gewinn visuell ähnlich zu anderen Rassen (Verwechslungen in Station 1)?
- **Studentgröße:** Beide Students gewinnen gleich viel (DeiT-Ti +0.55 pp, DeiT-S +0.58 pp). Einordnung: Die erwartete Abhängigkeit von der Kapazitätslücke (Cho & Hariharan 2019; Mirzadeh et al. 2020) zeigt sich hier nicht; mögliche Gründe: kurze Läufe, beide Students sind ImageNet-vortrainiert.
- **CNN- und ViT-Teacher sind nicht unterscheidbar** (DeiT-Ti: nicht unterscheidbar (Differenz -0.08 pp, im Rauschen); DeiT-S: nicht unterscheidbar (Differenz +0.32 pp, im Rauschen); Teacher-Accuracy ViT 96.1 %, CNN 94.8 %). Die These von DeiT (Touvron et al. 2021), ein CNN-Teacher gebe dem ViT seine induktive Verzerrung weiter, lässt sich hier nicht belegen. Mögliche Gründe: Unsere Students sind schon ImageNet-vortrainiert (bei DeiT lernten sie von Grund auf), und höchstens 15 Epochen mit Early Stopping sind kurz für Distillation (Beyer et al. 2022). Ehrliches Nullergebnis.
- **Temperatur/α:** Die Unterschiede im Sweep sind kleiner als die Seed-Streuung von DeiT-Ti (bestes T im Mittel: 4). Ehrliche Aussage: Bei diesem Datensatz ist Distillation robust gegenüber α und T; eine Empfehlung bräuchte mehrere Seeds je Zelle.
- **Datenmenge:** Gewinn durch KD mit 25 % der Bilder -0.56 pp, mit 100 % +0.55 pp. Mit wenig Daten ist der Gewinn nicht belastbar verschieden. Deutung: Die Seed-Streuung mit wenig Daten ist groß; die erwartete Wirkung (Teacher ersetzt fehlende Daten) ist hier nicht nachweisbar, ein ehrliches Nullergebnis.
- **Lohnt sich die Kompression?** DeiT-S + KD erreicht 97 % der Teacher-Accuracy mit 4.0× weniger Parametern. Mit den Latenzen aus Abschnitt 6 abwägen: Für welchen Einsatz (z. B. Mobilgerät) reicht das?
- **Latenz sinkt kaum** (DeiT-S 3.44 ms vs. Teacher 3.38 ms, Batch 1), obwohl GFLOPs um ein Vielfaches sinken: Bei Batch 1 auf der GPU dominiert der Overhead pro Layer, und DeiT-S hat genauso viele Blöcke (12) wie ViT-B. Der Vorteil zeigt sich auf CPU/Mobilgeräten oder beim Durchsatz mit großen Batches; im Paper erwähnen.
- **Rassen:** Gewinn durch KD vor allem bei Pomeranian, Staffordshire Bull Terrier, English Setter, Verlust bei German Shorthaired, Miniature Pinscher, Wheaten Terrier. Mit Beispielbildern begründen (Ähnlichkeit zu anderen Rassen, Bildqualität, Anzahl Trainingsbilder).

**Fragen, die die Diskussion beantworten sollte:** Warum hilft (oder nicht) Distillation hier? Ist der Effekt größer als die Seed-Streuung? Was bedeutet das für den Einsatz kleiner Modelle? Welche Einschränkungen hat das Experiment (ein Datensatz, kurze Läufe, nur Logit-Distillation)?

## Dateien

- `accuracy_vs_params.png`: Kernabbildung (Größe gegen Genauigkeit, Pfeil = Effekt der Distillation)
- `kd_gain.png`: Gewinn durch Distillation je Student und Teacher
- `kd_sweep.png`, `data_efficiency.png`, `speed_accuracy.png`, `per_breed_kd_gain.png`, `validation_curves.png`
- `tables.tex`: Zeilen der Haupttabelle für das Paper, `runs.csv`: alle Läufe
