"""Training entry point — reads YAML config, trains, saves best checkpoint."""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import ISIC2020Dataset
from model import FocalLoss, build_model


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    set_seed(cfg["train"]["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = ISIC2020Dataset(cfg["data"]["train_csv"], cfg["data"]["root"],
                               image_size=cfg["data"]["image_size"], training=True)
    val_ds = ISIC2020Dataset(cfg["data"]["val_csv"], cfg["data"]["root"],
                             image_size=cfg["data"]["image_size"], training=False)

    train_loader = DataLoader(train_ds, batch_size=cfg["data"]["batch_size"],
                              shuffle=True, num_workers=cfg["data"]["num_workers"])
    val_loader = DataLoader(val_ds, batch_size=cfg["data"]["batch_size"],
                            shuffle=False, num_workers=cfg["data"]["num_workers"])

    model = build_model(cfg["model"]["num_classes"], cfg["model"]["dropout"],
                        cfg["model"]["pretrained"]).to(device)

    weights = torch.tensor(cfg["train"]["class_weights"], dtype=torch.float32, device=device)
    criterion = FocalLoss(gamma=cfg["train"]["focal_loss_gamma"], weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"],
                            weight_decay=cfg["train"]["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["train"]["epochs"])
    scaler = torch.cuda.amp.GradScaler(enabled=cfg["train"]["mixed_precision"])

    out = Path(cfg["output"]["dir"]); out.mkdir(parents=True, exist_ok=True)
    best_auc = 0.0

    for epoch in range(cfg["train"]["epochs"]):
        model.train()
        for x, y in tqdm(train_loader, desc=f"epoch {epoch+1}/{cfg['train']['epochs']}"):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            with torch.cuda.amp.autocast(enabled=cfg["train"]["mixed_precision"]):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
        sched.step()

        model.eval()
        preds, labels = [], []
        with torch.inference_mode():
            for x, y in val_loader:
                x = x.to(device)
                p = torch.softmax(model(x), dim=1)[:, 1].cpu().numpy()
                preds.extend(p.tolist()); labels.extend(y.numpy().tolist())
        auc = roc_auc_score(labels, preds)
        print(f"epoch {epoch+1}  val ROC-AUC = {auc:.4f}")

        if auc > best_auc:
            best_auc = auc
            torch.save(model.state_dict(), out / "best.pt")
            print(f"  ✓ saved best.pt (AUC={auc:.4f})")


if __name__ == "__main__":
    main()
