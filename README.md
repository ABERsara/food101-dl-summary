# food101-dl-summary

Dish recognition from a photo: fine-tuning **EfficientNet-B2** (ImageNet weights, 288 px) on a
10-class subset of **Food-101** chosen to be easily confused (three beef cuts, three breakfast
dishes, four desserts). The project covers the full deep-learning lifecycle — real data cleaning,
augmentation, transfer learning and full fine-tuning — compared in a 4-stage ablation.

<a href="https://colab.research.google.com/github/ABERsara/food101-dl-summary/blob/main/notebooks/food101_dl_summary.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

## Results (run 3, Test set of 2,500 images, identical in all stages)

| Stage | Accuracy | Macro-F1 |
|---|---|---|
| 1 · Baseline (raw data, frozen backbone) | 79.84% | 79.78% |
| 2 · After cleaning | 79.08% | 78.99% |
| 3 · After augmentation | 79.04% | 78.93% |
| 4 · Full fine-tuning | **86.40%** | **86.35%** |

- Relative gain: **+8.2%** (Accuracy and Macro-F1). The 15% target was **not met** (it would
  require 91.8% from a 79.8% baseline). The baseline was not weakened and the classes were not changed.
- Error rate dropped from 20.2% to 13.6% (−32.5%), reported separately from the target definition.
- Remaining errors are concentrated in the look-alike pairs (steak ↔ filet mignon, chocolate cake ↔ mousse).

## Data cleaning — "the model proposes, a human decides"

- Corrupted files, colour mode, statistical outliers, and exact / near duplicates (MD5 + pHash);
  19 duplicates removed, 6 of them duplicates of Test images (leakage prevented).
- Label issues: an out-of-fold fine-tuned helper model + `cleanlab` proposed candidates; a human
  reviewed the 240 most suspicious images and decided: 53 removed, 31 relabelled (1.4% of the data).
- Automatic cleaning in runs 1–2 changed 22%–28% of the data and lowered accuracy; human review
  reduced the drop to 0.8 points.

## Repository

- `notebooks/food101_dl_summary.ipynb` — the full pipeline (built from `tools/build_nb.py`).
- `notebooks/pilot_clean_train.ipynb` — the run-3 pilot: cleaning candidates and a Val-only training pilot.
- `outputs/run3/` — results, figures and cleaning report of the final run; `outputs/pilot3/` — pilot outputs and human-review decisions.
- `docs/SPEC.md`, `logs/` — design decisions and a report per stage.

## Dataset

[Food-101](https://www.kaggle.com/datasets/kmader/food41) (Food Images, Food-101 on Kaggle).
The notebook downloads it via `torchvision.datasets.Food101` (no Kaggle token required).

## Citation

Bossard, L., Guillaumin, M., & Van Gool, L. (2014). *Food-101 – Mining Discriminative
Components with Random Forests.* European Conference on Computer Vision (ECCV).
