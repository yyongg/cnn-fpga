"""MNIST data loading."""

from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor


def get_data_loader(batch_size=32, root="data"):
    """Return a shuffled DataLoader over the MNIST training set, downloading it if needed."""
    train_data = datasets.MNIST(root=root, train=True, download=True, transform=ToTensor())
    return DataLoader(train_data, batch_size=batch_size, shuffle=True)
