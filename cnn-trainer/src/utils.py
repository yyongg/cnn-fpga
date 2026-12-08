"""Shared helpers: device selection, checkpoints, preprocessing, metrics and files."""

import os
import time

import torch
from PIL import Image, ImageOps
from torchvision.transforms import ToTensor


def get_device():
    """Return the best available device: MPS, then CUDA, then CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def save_model(model, file_path):
    """Save the model's state dict to file_path."""
    torch.save(model.state_dict(), file_path)
    print(f"Model saved to {file_path}")


def load_model(model, file_path, device):
    """Load weights from file_path into model, move it to device and return it."""
    model.load_state_dict(torch.load(file_path, map_location=device, weights_only=True))
    print(f"Model loaded from {file_path}")
    return model.to(device)


def preprocess_image(image_path, device):
    """Load an image as an inverted grayscale tensor of shape (1, 1, H, W).

    Inverting turns dark-on-light drawings into MNIST's light-on-dark style.
    """
    with Image.open(image_path) as img:
        img = ImageOps.invert(img.convert("L"))
    return ToTensor()(img).unsqueeze(0).to(device)


def calculate_accuracy(y_pred, y_true):
    """Return the fraction of logits in y_pred whose argmax matches y_true."""
    return (y_pred.argmax(dim=1) == y_true).float().mean().item()


def print_training_progress(epoch, loss, accuracy):
    """Print one line of epoch, loss and accuracy."""
    print(f"Epoch: {epoch} | Loss: {loss:.4f} | Accuracy: {accuracy:.2%}")


class Timer:
    """Context manager that prints the wall-clock time spent in its block."""

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed = time.perf_counter() - self.start
        print(f"Time elapsed: {self.elapsed:.2f} seconds")


def create_directory(directory_path):
    """Create directory_path (and parents) if it does not already exist."""
    os.makedirs(directory_path, exist_ok=True)


def list_images_in_directory(directory_path, extensions=(".png", ".jpg", ".jpeg")):
    """Return paths of files in directory_path with one of the given extensions."""
    return [
        os.path.join(directory_path, f)
        for f in os.listdir(directory_path)
        if f.lower().endswith(extensions)
    ]
