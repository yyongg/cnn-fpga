"""Predict the digit in a 28x28 MNIST picture.

Usage: python src/evaluate.py <image_path>
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image
from torchvision.transforms import ToTensor

from utils import get_device, load_model

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    path = Path(sys.argv[1])
    device = get_device()
    with Image.open(path) as img:
        x = ToTensor()(img.convert("L")).unsqueeze(0)
    with torch.no_grad():
        label = load_model(device=device)(x.to(device)).argmax().item()
    print(f"Predicted Label: {label}")
    plt.imshow(x.squeeze(), cmap="gray")
    plt.title(f"Predicted Label: {label}")
    plt.axis("off")
    plt.savefig(path.with_name(f"{path.stem}_prediction.png"))
    plt.show()
