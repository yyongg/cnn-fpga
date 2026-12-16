"""Time the trained model on this computer, picture by picture, to compare with the FPGA.

Usage: python src/benchmark.py [folder or pictures ...] [--device cpu|cuda|mps]

Default: every picture in test_data/. Uses time_pictures() from
hw/pynq/cnn_pynq.py, the same code that times the accelerator on the board,
so the two tables measure the same steps (load the picture, classify it).
"""

import argparse
import platform
import sys
from pathlib import Path

import torch

from model import QuantMNIST
from utils import get_device, load_model

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "hw" / "pynq"))
from cnn_pynq import find_pictures, time_pictures  # noqa: E402  (same timing code as the board)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pictures", nargs="*", default=["test_data"],
                        help="folders or picture files (default: test_data)")
    parser.add_argument("--device", help="cpu, cuda or mps (default: the best available)")
    parser.add_argument("--model", default="model_state.pt")
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else get_device()
    model = load_model(QuantMNIST(), args.model, device).eval()

    def predict(image_u8):
        # Same as training (ToTensor): uint8 0..255 -> float 0..1, shape (1, 1, 28, 28)
        x = torch.from_numpy(image_u8).to(device, torch.float32).div_(255).view(1, 1, 28, 28)
        with torch.inference_mode():
            return int(model(x).argmax(dim=1).item())   # .item() also waits for a GPU

    if device.type == "cuda":
        name = torch.cuda.get_device_name(device)
    else:
        name = f"{platform.processor() or platform.machine()}, {torch.get_num_threads()} threads"
    time_pictures(find_pictures(args.pictures), predict, f"PC PyTorch ({device.type}: {name})")


if __name__ == "__main__":
    main()
