# food101-dl-summary

Dish recognition from a photo: fine-tuning **EfficientNet-B0** on a 10-class subset of
**Food-101**, covering the full deep-learning lifecycle — real data cleaning, augmentation,
transfer learning and full fine-tuning — compared across a 4-stage ablation.

> **Status: Work in progress.** This is the bootstrap stage. All reported metrics will come
> from a full Google Colab run (not yet available); nothing here is a result yet.

## Dataset

[Food-101](https://www.kaggle.com/datasets/kmader/food41) (Food Images, Food-101 on Kaggle).
The notebook downloads it via `torchvision.datasets.Food101` (no Kaggle token required).

## Open in Colab

_The notebook is added in a later stage — the "Open in Colab" badge will go here._

## Citation

Bossard, L., Guillaumin, M., & Van Gool, L. (2014). *Food-101 – Mining Discriminative
Components with Random Forests.* European Conference on Computer Vision (ECCV).
