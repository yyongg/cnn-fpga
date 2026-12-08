"""Predict the digit in an image with the trained CNN.

Usage: python src/evaluate.py <image_path>
"""

import os
import sys

import matplotlib.pyplot as plt
import torch

from model import ImageClassifier
from utils import get_device, load_model, preprocess_image


def predict_image(image_path, model_path="model_state.pt", device=None):
    """Predict the digit in image_path, save and show the image with its label, and return the label."""
    device = device or get_device()
    model = load_model(ImageClassifier(), model_path, device)
    model.eval()

    img_tensor = preprocess_image(image_path, device)
    with torch.no_grad():
        predicted_label = model(img_tensor).argmax().item()

    plt.imshow(img_tensor.squeeze().cpu(), cmap="gray")
    plt.title(f"Predicted Label: {predicted_label}")
    plt.axis("off")
    plt.savefig(f"{os.path.splitext(image_path)[0]}_prediction.png")
    plt.show()

    print(f"Predicted Label: {predicted_label}")
    return predicted_label


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python src/evaluate.py <image_path>")

    image_path = sys.argv[1]
    if not os.path.exists(image_path):
        sys.exit(f"Error: File '{image_path}' not found.")

    predict_image(image_path)
