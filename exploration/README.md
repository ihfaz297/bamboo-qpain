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
- Backgrounds often contain more bamboo, probably the same species, so "background" is not purely location.
- Masks come from a depth model and were only checked by eye (`results/stem_masks_sample.png`).
- One frozen backbone and one random draw of backgrounds.

Scripts: `cue_probe.py`, `stem_masks.py` (run first), `background_test.py`.
