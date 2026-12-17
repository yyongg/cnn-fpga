"""Shared helpers: device selection, checkpoints and image loading."""

import torch
from PIL import Image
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
    """Load a 28x28 MNIST picture (light digit on dark) as a tensor of shape (1, 1, 28, 28)."""
    with Image.open(image_path) as img:
        img = img.convert("L")
    return ToTensor()(img).unsqueeze(0).to(device)
