import torch

from model import QuantMNIST


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(path="model_state.pt", device=None):
    """Load the trained QuantMNIST in eval mode."""
    device = device or get_device()
    model = QuantMNIST().to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.eval()
