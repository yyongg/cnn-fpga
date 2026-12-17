"""Time the trained model on this PC, picture by picture, to compare with the FPGA.

Uses the same time_pictures() and plot_pictures() as the board (hw/pynq/cnn_pynq.py).
"""

import argparse
import platform
import sys
from pathlib import Path

import matplotlib
import torch

from utils import get_device, load_model

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "hw" / "pynq"))
from cnn_pynq import find_pictures, plot_pictures, time_pictures  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("pictures", nargs="*", default=["test_data"])
parser.add_argument("--device", help="cpu, cuda or mps (default: best available)")
parser.add_argument("--model", default="model_state.pt")
parser.add_argument("--plot", default=REPO / "media" / "inference_timings_pc.png", type=Path)
parser.add_argument("--show", action="store_true", help="also open the picture grid")
args = parser.parse_args()

device = torch.device(args.device) if args.device else get_device()
model = load_model(args.model, device)


def predict(image_u8):
    x = torch.from_numpy(image_u8).to(device, torch.float32).div_(255).view(1, 1, 28, 28)
    with torch.inference_mode():
        return model(x).argmax().item()


if device.type == "cuda":
    name = torch.cuda.get_device_name(device)
else:
    name = f"{platform.processor() or platform.machine()}, {torch.get_num_threads()} threads"
rows = time_pictures(find_pictures(args.pictures), predict, f"PC PyTorch ({device.type}: {name})")

if not args.show:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

args.plot.parent.mkdir(parents=True, exist_ok=True)
plot_pictures(rows).savefig(args.plot, dpi=100)
print(f"\nPicture grid saved to {args.plot}")
if args.show:
    plt.show()
