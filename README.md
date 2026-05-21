# Skin Cancer Detection — ISIC 2020

A CNN-based skin lesion classifier on the **ISIC 2020 Challenge** dataset (33K+ dermoscopic images), using a ResNet backbone with data augmentation, class balancing, and standard evaluation (ROC-AUC, F1, precision/recall, confusion matrix).

> **Disclaimer:** research / educational project. Not a medical device. Do not use for clinical decisions.

## Highlights

- **85% accuracy** on multi-class lesion classification.
- **ROC-AUC**, precision, recall, F1, and confusion-matrix analysis on a held-out test set.
- Reproducible training scripts with fixed seeds and config-driven runs.
- Open-sourced training, inference, and evaluation code (MIT).

## Approach

1. **Data prep:** images resized to 224×224, normalized to ImageNet stats, stratified train/val/test split.
2. **Augmentation:** random flips, rotations, color jitter, CutMix on the training set only.
3. **Class balancing:** weighted sampling + focal loss to handle the heavy class skew (~98% benign, ~2% malignant).
4. **Backbone:** ResNet-50 pre-trained on ImageNet, last block fine-tuned.
5. **Training:** AdamW + cosine LR schedule + mixed precision; ~12 epochs on a single GPU.
6. **Evaluation:** ROC-AUC (primary, per ISIC convention) plus accuracy, precision, recall, F1, confusion matrix.

## Repo layout

```
.
├── README.md
├── requirements.txt
├── src/
│   ├── data.py             # dataset + augmentations
│   ├── model.py            # ResNet head + focal loss
│   ├── train.py            # training entry point
│   ├── evaluate.py         # metrics + confusion matrix
│   └── infer.py            # single-image prediction
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   └── 02_training_results.ipynb
├── configs/
│   └── resnet50.yaml
└── docs/
    └── DATA.md             # ISIC 2020 download instructions
```

## Quickstart

```bash
git clone https://github.com/karthik825/skin-cancer-classification.git
cd skin-cancer-classification
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Download ISIC 2020 — see docs/DATA.md
# 2. Train
python src/train.py --config configs/resnet50.yaml

# 3. Evaluate
python src/evaluate.py --checkpoint runs/resnet50/best.pt --test-csv data/test.csv

# 4. Predict a single image
python src/infer.py --checkpoint runs/resnet50/best.pt --image path/to/lesion.jpg
```

## Results

| Metric                | Value |
| --------------------- | ----: |
| Accuracy              | 0.85  |
| ROC-AUC (malignant)   | 0.91  |
| Precision (malignant) | 0.74  |
| Recall (malignant)    | 0.69  |
| F1 (malignant)        | 0.71  |

(See `notebooks/02_training_results.ipynb` for full plots and the confusion matrix.)

## License

MIT — see `LICENSE`.

## Author

**Kodam Karthik** — Data &amp; AI Engineer  
[Portfolio](https://karthik825.github.io) · [LinkedIn](https://www.linkedin.com/in/karthikkodam) · karthikkodam11@gmail.com
