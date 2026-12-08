"""CNN model definition."""

from torch import nn


class ImageClassifier(nn.Module):
    """Three-layer CNN for 28x28 grayscale MNIST digits (10 classes)."""

    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3),   # -> 32x26x26
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3),  # -> 64x24x24
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3),  # -> 64x22x22
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 22 * 22, 10),
        )

    def forward(self, x):
        """Return class logits for a batch of images of shape (N, 1, 28, 28)."""
        return self.model(x)
