"""ISIC 2020 dataset + augmentations."""
from __future__ import annotations

from pathlib import Path

import cv2
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import transforms


def build_transforms(image_size: int, training: bool) -> transforms.Compose:
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    if training:
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((image_size + 32, image_size + 32)),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


class ISIC2020Dataset(Dataset):
    """Loads dermoscopic images and binary labels from a CSV with columns `image`, `target`."""

    def __init__(self, csv_path: str, root: str, image_size: int = 224, training: bool = True):
        self.df = pd.read_csv(csv_path)
        self.root = Path(root)
        self.tx = build_transforms(image_size, training)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        path = self.root / f"{row['image']}.jpg"
        img = cv2.imread(str(path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return self.tx(img), torch.tensor(int(row["target"]), dtype=torch.long)
