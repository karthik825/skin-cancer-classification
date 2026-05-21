"""Single-image inference helper."""
from __future__ import annotations

import argparse

import cv2
import torch

from data import build_transforms
from model import build_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--image-size", type=int, default=224)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    img = cv2.cvtColor(cv2.imread(args.image), cv2.COLOR_BGR2RGB)
    x = build_transforms(args.image_size, training=False)(img).unsqueeze(0).to(device)
    with torch.inference_mode():
        prob = torch.softmax(model(x), dim=1)[0].cpu().tolist()
    print(f"benign = {prob[0]:.4f}   malignant = {prob[1]:.4f}")


if __name__ == "__main__":
    main()
