# Data quality: Oxford-IIIT Pet, `dogs`

4978 images, 25 breeds. Splits: trainval 2492, test 2486. Source: Parkhi et al., CVPR 2012, CC BY-SA 4.0.

## Findings

- Class balance: 189–200 images per breed (ratio 1.06), nearly balanced.
- 33 images are grayscale in content (all channels equal).
- Median image size 500×375 px; 133 images with a shorter side < 224 px (are upscaled).
- The animal covers 40 % of the image on average; 123 images with < 10 % (background dominates).
- No exact duplicates found.

## Images per breed

| Breed | test | trainval | total |
|---|---|---|---|
| American Bulldog | 100 | 100 | 200 |
| American Pit Bull Terrier | 100 | 100 | 200 |
| Basset Hound | 100 | 100 | 200 |
| Beagle | 100 | 100 | 200 |
| Chihuahua | 100 | 100 | 200 |
| German Shorthaired | 100 | 100 | 200 |
| English Setter | 100 | 100 | 200 |
| Havanese | 100 | 100 | 200 |
| Great Pyrenees | 100 | 100 | 200 |
| Yorkshire Terrier | 100 | 100 | 200 |
| Wheaten Terrier | 100 | 100 | 200 |
| Japanese Chin | 100 | 100 | 200 |
| Leonberger | 100 | 100 | 200 |
| Pomeranian | 100 | 100 | 200 |
| Miniature Pinscher | 100 | 100 | 200 |
| Saint Bernard | 100 | 100 | 200 |
| Pug | 100 | 100 | 200 |
| Samoyed | 100 | 100 | 200 |
| Shiba Inu | 100 | 100 | 200 |
| Scottish Terrier | 99 | 100 | 199 |
| Boxer | 99 | 100 | 199 |
| Keeshond | 99 | 100 | 199 |
| English Cocker Spaniel | 100 | 96 | 196 |
| Newfoundland | 100 | 96 | 196 |
| Staffordshire Bull Terrier | 89 | 100 | 189 |

Figures: `class_counts.png`, `examples.png` (yellow: outline of the mask). Raw data: `images.csv`.
