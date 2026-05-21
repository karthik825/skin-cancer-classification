"""Evaluate a trained checkpoint on a held-out test CSV."""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, roc_auc_score,
)
from torch.utils.data import DataLoader

from data import ISIC2020Dataset
from model import build_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--test-csv", required=True)
    parser.add_argument("--root", default="data/")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    ds = ISIC2020Dataset(args.test_csv, args.root, args.image_size, training=False)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

    probs, labels = [], []
    with torch.inference_mode():
        for x, y in loader:
            p = torch.softmax(model(x.to(device)), dim=1)[:, 1].cpu().numpy()
            probs.extend(p.tolist()); labels.extend(y.numpy().tolist())

    preds = (np.array(probs) > 0.5).astype(int)
    print(f"Accuracy = {accuracy_score(labels, preds):.4f}")
    print(f"ROC-AUC  = {roc_auc_score(labels, probs):.4f}")
    print("\nClassification report:")
    print(classification_report(labels, preds, digits=4))
    print("Confusion matrix:")
    print(confusion_matrix(labels, preds))


if __name__ == "__main__":
    main()
