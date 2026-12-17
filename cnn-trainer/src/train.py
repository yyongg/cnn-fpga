"""Train the CNN on MNIST and save its weights.

Usage: python src/train.py [epochs]
"""

import sys

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor

from model import QuantMNIST
from utils import get_device


def train(epochs=10, lr=1e-3, path="model_state.pt"):
    device = get_device()
    print(f"Using device: {device}")
    data = DataLoader(datasets.MNIST("data", train=True, download=True, transform=ToTensor()),
                      batch_size=32, shuffle=True)
    model = QuantMNIST().to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for epoch in range(1, epochs + 1):
        total = 0.0
        for images, labels in data:
            loss = torch.nn.functional.cross_entropy(model(images.to(device)), labels.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        losses.append(total / len(data))
        print(f"Epoch {epoch}/{epochs}, Loss: {losses[-1]:.4f}")
    torch.save(model.state_dict(), path)
    print(f"Model saved to {path}")
    return losses


if __name__ == "__main__":
    losses = train(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
    plt.plot(range(1, len(losses) + 1), losses, marker="o")
    plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid()
    plt.savefig("training_loss_curve.png")
    plt.show()
