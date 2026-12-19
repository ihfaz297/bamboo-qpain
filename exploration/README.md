# Stem or background?

Frozen ResNet18 features + logistic regression, 5 folds grouped by runs of consecutive photos. Mean accuracy.

| Trained and tested on | Accuracy |
|---|---|
| Full photo | 84.4% |
| Stem only | 78.4% |
| Background only | 72.4% |
| Background only, stem hole filled in | 71.5% |
| Outline only | 48.9% |

Stems pasted onto other photos' backgrounds:

| Training | Full photo | Same-species background | Other-species background | Names the background's species |
|---|---|---|---|---|
| Full photos | 84.4% | 77.8% | 49.9% | 18.0% |
| Full photos + random backgrounds | 81.0% | 77.0% | 68.5% | 6.7% |

Backgrounds come from the same fold as the photo, so no test background is seen in training.

Limits:
- All BambooBD photos come from one site (BFRI, Chittagong), so nothing here tests a new place.
- Backgrounds often contain more bamboo, probably the same species, so "background" is not purely location.
- Masks come from a depth model and were only checked by eye (`results/stem_masks_sample.png`).
- One frozen backbone and one random draw of backgrounds here; the next two sections use five networks and three draws.

# Five-CNN voting baseline

The method of Sawarkar et al. (Appl. Sci. 2024, 14, 1023) on BambooBD: AlexNet, VGG16, ResNet18, VGG19 and GoogLeNet with
frozen ImageNet weights, a retrained last layer, and majority voting. All numbers are accuracy of the five-network vote.

| Last layer | Random split | Blocks of 20 | Blocks of 40 | Same-species background | Other-species background | Other-species background, trained with random backgrounds |
|---|---|---|---|---|---|---|
| Paper's settings | 88.5% | 81.8% | 77.8% | 75.4% | 49.3% | 59.8% |
| Logistic regression | 94.7% | 88.2% | 84.8% | 81.6% | 53.3% | 75.6% |

- Voting beats ResNet18 alone by 3.8 points with logistic regression (95% CI 1.9 to 5.7; blocks of 20).
- With logistic regression, random minus blocks of 20 is 6.5 points (3.8 to 9.9), and same- minus other-species background is 28.4 (24.7 to 32.2).
- Background tests use the blocks-of-20 folds and average three random draws of backgrounds.
- The paper doesn't state its optimiser; SGD with momentum 0.9 is assumed. Its learning rate falls 100-fold every 3 epochs.
- This tests the method on a different dataset. It does not show how much the paper's own 92.8% would change.

# Quantum layer on swapped backgrounds

ResNet18 features, 5 folds x 3 seeds, three draws of backgrounds. Mean accuracy.

| Training | Tested on | q_ry | c_twin | c_dense | none | q_zz |
|---|---|---|---|---|---|---|
| Normal | Full photo | 70.2 | 70.9 | 70.8 | 73.9 | 29.2 |
| Normal | Same-species background | 61.9 | 63.7 | 63.3 | 65.8 | 26.7 |
| Normal | Other-species background | 39.2 | 40.0 | 40.0 | 41.6 | 21.0 |
| Random backgrounds | Full photo | 69.8 | 69.1 | 68.0 | 70.2 | 28.6 |
| Random backgrounds | Same-species background | 65.4 | 66.2 | 64.0 | 65.9 | 27.5 |
| Random backgrounds | Other-species background | 53.1 | 52.0 | 51.6 | 53.3 | 22.1 |

- RY and its classical twin are within 2 points everywhere, and every 95% interval for accuracy includes 0.
- RY's drop from same- to other-species background is 1.9 points smaller than the twin's after random-background training
  (0.3 to 3.6), but not clearly smaller after normal training (1.0, -0.3 to 2.5). It is one of many comparisons, and having
  no middle layer shows a similar 1.5 points, so it is not evidence of a quantum benefit.

Intervals resample whole photo groups. They do not cover retraining on other data.

Scripts: `cue_probe.py`, `stem_masks.py` (run first), `background_test.py`, `multi_features.py`, `quantum_swap.py`, `voting_test.py`.

# Fine-tuned five CNNs (Kaggle GPU)

All of each network fine-tuned, 15 epochs, 5 grouped folds x 3 seeds (`kaggle/finetune_gpu.py`, summarised by
`kaggle/summarise.py`). Mean accuracy over seeds; the vote of five is taken per seed.

| Training / tested on | ResNet18 | AlexNet | GoogLeNet | VGG16 | VGG19 | Vote of five |
|---|---|---|---|---|---|---|
| Normal / full photo | 92.2 | 88.2 | 90.4 | 92.3 | 92.6 | 93.9 |
| Normal / same-species background | 89.0 | 81.6 | 83.5 | 89.9 | 88.5 | 91.4 |
| Normal / other-species background | 63.4 | 47.4 | 59.6 | 65.8 | 65.9 | 67.6 |
| Random backgrounds / full photo | 91.0 | 87.0 | 89.3 | 90.7 | 90.8 | 93.2 |
| Random backgrounds / other-species background | 87.3 | 78.2 | 83.7 | 87.1 | 87.9 | 89.3 |
| Stem only (region of interest) | 89.1 | 84.5 | 87.4 | 89.3 | 89.5 | 91.1 |
| Random split / full photo | 97.3 | 95.7 | 96.2 | 97.1 | 97.5 | 98.2 |

- Fine-tuning does not remove the leak: a random split still scores 4.4 to 7.4 points higher, and every 95% interval
  excludes 0 (vote of five: 4.4, 2.3 to 6.9).
- Nor the background shortcut: on other-species backgrounds the vote falls 23.9 points (20.9 to 26.8), and networks
  name the background's species 14 to 22% of the time.
- Training with random backgrounds recovers most of it (vote +21.8 on other-species backgrounds, 18.8 to 24.8) and costs
  0.7 points on normal photos (-1.6 to 0.1).
- The stem alone is 2.8 points below the full photo (vote, -4.3 to -1.5), so the background carries real but
  partly spurious information.

Full numbers: `results/finetune_gpu.csv`, `results/finetune_gpu_differences.csv`; predictions in
`results/finetune_gpu_predictions.npz`.

## Six more fine-tuned networks (Kaggle GPU)

`kaggle/finetune_more.py` fine-tunes DenseNet121, EfficientNet-B0, Inception-v3, MobileNetV2, ConvNeXt-Tiny and DINOv3
ViT-S/16 with the recipe of `finetune_gpu.py` (normal, random-background and random-split training; 5 folds x 3 seeds,
270 runs, 3.4 h on two T4s). `python kaggle/summarise.py <output folder> more` writes `results/finetune_more*.csv`.

| Accuracy (%) | DenseNet121 | EffNet-B0 | Inception-v3 | MobileNetV2 | ConvNeXt-T | DINOv3 ViT-S | vote of six | vote of eleven |
|---|---|---|---|---|---|---|---|---|
| normal, original photo | 92.5 | 90.6 | 90.4 | 91.7 | 94.3 | 94.7 | 95.1 | 94.8 |
| normal, other-species background | 67.6 | 46.4 | 65.9 | 58.5 | 61.5 | 50.6 | 67.1 | 68.4 |
| random backgrounds, other-species background | 89.5 | 83.1 | 84.7 | 85.1 | 91.7 | 90.3 | 91.4 | 91.2 |
| random split, original photo | 97.3 | 95.6 | 96.4 | 96.9 | 98.9 | 98.9 | 98.7 | 98.5 |

- The random split inflates every network by 4.1–6.0 points; every 95% interval is above zero.
- DINOv3 is the most accurate single network but relies on the background most: 41.2 points lost when the background
  changes species, and 32% of those photos are assigned to the background's species (1.4% after random-background
  training).
