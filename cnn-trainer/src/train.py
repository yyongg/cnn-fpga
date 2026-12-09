"""Train the CNN on MNIST, save its weights and plot the loss curve.

Usage: python src/train.py [epochs]
"""

import sys

import matplotlib.pyplot as plt
from torch.nn import CrossEntropyLoss
from torch.optim import Adam

from data_loader import get_data_loader
from model import QuantMNIST
from utils import get_device, save_model


def train_model(epochs=10, lr=1e-3, device=None, model_path="model_state.pt"):
    """Train a QuantMNIST model, save it to model_path and return per-epoch losses."""
    device = device or get_device()
    model = QuantMNIST().to(device)
    model.train()
    optimizer = Adam(model.parameters(), lr=lr)
    loss_fn = CrossEntropyLoss()
    data_loader = get_data_loader()
    loss_history = []

    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            loss = loss_fn(model(images), labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        loss_history.append(total_loss / len(data_loader))
        print(f"Epoch {epoch}/{epochs}, Loss: {loss_history[-1]:.4f}")

    save_model(model, model_path)
    return loss_history


def plot_loss(loss_history, out_path="training_loss_curve.png"):
    """Plot per-epoch loss, save it to out_path and show it."""
    plt.plot(range(1, len(loss_history) + 1), loss_history, marker="o")
    plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid()
    plt.savefig(out_path)
    plt.show()


if __name__ == "__main__":
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    device = get_device()
    print(f"Using device: {device}")
    plot_loss(train_model(epochs=epochs, device=device))
