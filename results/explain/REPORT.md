# Why this breed and not the other? Explanation methods

Generated automatically by `scripts/report_explain.py` (`make explain`). Models: the teachers of station 2 (best ViT and best CNN by validation) and the second CNN, seed 1 each.

> **Lecture reference:** attention and attention visualisation (lecture 03), "What does the model really learn?" and "high accuracy does not prove that the right thing was learned" (lecture 04). The head analysis uses the annotations of the dataset, the deletion curve checks whether an explanation holds.

## 1. Why A and not B? Contrastive maps

For the most frequent confusions from station 1, every row shows a test image of breed A: Grad-CAM for A, Grad-CAM for B and the **contrastive map** with the target `logit_A − logit_B`. Red marks the image parts that speak for A *and against* B. The last column (occlusion) is an independent check without gradients.

- `contrastive_convnext_t.png`
- `contrastive_resnet_50.png`
- `contrastive_vit_lora_r_4.png`

## 2. Is the explanation correct? Deletion test

The 16×16 patches marked as important are painted grey first. If the probability of the correct class falls faster than with random deletion, the method really shows what the model relies on. **Smaller area = more faithful explanation.**

| Model | Method | p (0 % deleted) | p (10 %) | p (30 %) | Area ↓ | Images |
|---|---|---|---|---|---|---|
| ViT LoRA r=4 | Grad-CAM | 93.9 | 87.9 | 75.5 | 0.780 | 300 |
| ViT LoRA r=4 | Attention Rollout | 93.9 | 80.1 | 59.0 | 0.648 | 300 |
| ViT LoRA r=4 | Occlusion | 93.9 | 71.3 | 58.6 | 0.638 | 300 |
| ViT LoRA r=4 | random (reference) | 93.9 | 93.7 | 91.6 | 0.916 | 300 |
| ConvNeXt-T | Grad-CAM | 93.3 | 84.0 | 67.7 | 0.729 | 300 |
| ConvNeXt-T | Occlusion | 93.3 | 68.3 | 52.6 | 0.590 | 300 |
| ConvNeXt-T | random (reference) | 93.3 | 92.4 | 89.0 | 0.885 | 300 |
| ResNet-50 | Grad-CAM | 87.3 | 9.5 | 4.5 | 0.118 | 300 |
| ResNet-50 | Occlusion | 87.3 | 39.2 | 22.6 | 0.291 | 300 |
| ResNet-50 | random (reference) | 87.3 | 86.6 | 60.8 | 0.626 | 300 |

## 3. Head, body or background?

Share of the saliency in the annotated **head box**, on the **rest of the dog** (mask without head) and in the **background**, each divided by the region's share of the area: 1 = proportional to the area, > 1 = the model preferentially looks there. Validation split (only it has head boxes; these images were not used for training).

| Model | Method | Head | Rest of dog | Background | Images |
|---|---|---|---|---|---|
| ViT LoRA r=4 | Grad-CAM | 1.29 | 1.14 | 0.93 | 250 |
| ViT LoRA r=4 | Attention Rollout | 1.29 | 1.07 | 0.93 | 250 |
| ViT LoRA r=4 | Occlusion | 3.38 | 1.01 | 0.49 | 250 |
| ConvNeXt-T | Grad-CAM | 2.20 | 1.02 | 0.78 | 250 |
| ConvNeXt-T | Occlusion | 3.66 | 0.93 | 0.48 | 250 |
| ResNet-50 | Grad-CAM | 3.08 | 1.20 | 0.23 | 250 |
| ResNet-50 | Occlusion | 3.13 | 1.25 | 0.49 | 250 |

Examples: `head_examples.png` (white box = annotated head).

## 4. Do ViT and CNN look at the same thing?

Overlap (IoU) of the most important 20 % of the image (Grad-CAM) between two models, validation split. For comparison: two random maps with 20 % area overlap with IoU ≈ 0.11 on average.

| Model A | Model B | IoU of top 20 % | Images |
|---|---|---|---|
| ViT LoRA r=4 | ConvNeXt-T | 0.15 | 250 |
| ViT LoRA r=4 | ResNet-50 | 0.16 | 250 |
| ConvNeXt-T | ResNet-50 | 0.28 | 250 |

## 5. Findings (material for the discussion)

Derived from the numbers; wording and weighting are your job.

- **Contrastive maps:** describe in the figures *which* image parts separate A from B (head shape, snout, ears, coat, build). Oxford-IIIT Pet has no annotations for ears or eyes; this assignment is your qualitative observation and should be supported by several examples. If Grad-CAM and occlusion agree, the statement is more reliable.
- **Faithfulness (ViT LoRA r=4):** Occlusion is the most faithful (area 0.638 compared with 0.916 for random deletion, 30 % smaller). All methods lie below the random reference: the marked regions contribute more to the decision than random ones. The larger the gap, the more the map may be interpreted.
- **Faithfulness (ConvNeXt-T):** Occlusion is the most faithful (area 0.590 compared with 0.885 for random deletion, 33 % smaller). All methods lie below the random reference: the marked regions contribute more to the decision than random ones. The larger the gap, the more the map may be interpreted.
- **Faithfulness (ResNet-50):** Grad-CAM is the most faithful (area 0.118 compared with 0.626 for random deletion, 81 % smaller). All methods lie below the random reference: the marked regions contribute more to the decision than random ones. The larger the gap, the more the map may be interpreted.
- **Caution (ResNet-50):** random painting alone already lowers the confidence strongly (87 % → 10 %). The model is therefore generally sensitive to grey areas (cf. the variant "dog only on grey" in station 3). So only compare the areas of this model with each other, not with other models.
- **Head:** with the most faithful method of each model (section 2), the saliency on the head is ConvNeXt-T 3.7× (Occlusion), ViT LoRA r=4 3.4× (Occlusion), ResNet-50 3.1× (Grad-CAM) above its share of the area. All models therefore rely on the head to a similar degree. Breeds differ mainly at the head (snout, ears, eye region); this is the same region a human uses too. The background is below 1, in line with the background tests in station 3.
- **Methods contradict each other (ViT LoRA r=4):** head focus with Grad-CAM 1.3×, with occlusion 3.4×. Grad-CAM is known to be unreliable for ViTs (Chefer et al., CVPR 2021); here the method that does better in the deletion test counts.
- **Agreement:** ViT LoRA r=4 and ConvNeXt-T overlap with only IoU 0.15 (hardly more than two random maps, chance ≈ 0.11). Equal accuracy therefore does not mean that the models use the same image parts; this fits the guiding question "What do vision transformers see?". Limitation: the agreement is based on Grad-CAM, which does worst for the ViT in the deletion test; moreover the maps differ in resolution (ViT 14×14 patches, CNNs 7×7). That the two CNNs agree more with each other than with the ViT is the more robust result.

## Sources (cite in the paper)

- Selvaraju et al., Grad-CAM, ICCV 2017; implementation: Gildenblat et al., pytorch-grad-cam (github.com/jacobgil/pytorch-grad-cam)
- Zeiler & Fergus, Visualizing and Understanding Convolutional Networks, ECCV 2014 (Occlusion); implementation: Kokhlikyan et al., Captum, 2020 (captum.ai)
- Abnar & Zuidema, Quantifying Attention Flow in Transformers, ACL 2020 (Attention Rollout, own code)
- Prabhushankar et al., Contrastive Explanations in Neural Networks, ICIP 2020 (idea of the contrastive map)
- Petsiuk et al., RISE, BMVC 2018 (deletion metric)
- Chefer et al., Transformer Interpretability Beyond Attention Visualization, CVPR 2021 (limits of Grad-CAM for ViTs)
- Parkhi et al., Cats and Dogs, CVPR 2012 (Oxford-IIIT Pet with head boxes)

## Files

- `contrastive_*.png`, `head_examples.png`, `deletion_curves.png`
- `faithfulness.csv`, `head_focus.csv`, `agreement.csv`, `runs.json`
