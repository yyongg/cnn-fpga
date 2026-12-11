"""Run the CNN accelerator overlay on a PYNQ-Z2.

Copy this folder to the board (cnn_accel.bit, cnn_accel.hwh, model_params.json,
test_images.npz and this script), then on the board:

    sudo python3 cnn_pynq.py              # accuracy + timing on the saved MNIST test images
    sudo python3 cnn_pynq.py digit.png    # classify one 28x28 image (dark digit on light background)
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from pynq import Overlay, allocate

HERE = Path(__file__).resolve().parent


class CnnAccel:
    """Driver for the overlay: AXI DMA in (784 int8 pixels), out (10 scores + digit)."""

    def __init__(self, bitfile=HERE / "cnn_accel.bit", params=HERE / "model_params.json"):
        self.overlay = Overlay(str(bitfile))
        self.dma = self.overlay.dma
        p = json.loads(Path(params).read_text())
        # uint8 pixel -> int8 network input, computed with the same float math as training
        self.lut = np.array(p["input_lut"], dtype=np.int8)
        self.logit_scale = p["logit_scale"]
        self.in_buf = allocate(shape=(784,), dtype=np.int8)
        self.out_buf = allocate(shape=(11,), dtype=np.int32)

    def predict(self, image_u8):
        """Classify a 28x28 uint8 MNIST-style image (light digit on dark background).

        Returns (digit, integer scores); scores * logit_scale are the float logits.
        """
        self.in_buf[:] = self.lut[np.asarray(image_u8, dtype=np.uint8).reshape(784)]
        self.in_buf.flush()
        self.dma.recvchannel.transfer(self.out_buf)
        self.dma.sendchannel.transfer(self.in_buf)
        self.dma.sendchannel.wait()
        self.dma.recvchannel.wait()
        self.out_buf.invalidate()
        return int(self.out_buf[10]), np.array(self.out_buf[:10])


def run_test_set(accel):
    data = np.load(HERE / "test_images.npz")
    images, labels, expected = data["images"], data["labels"], data["expected_pred"]
    preds = np.empty(len(images), dtype=np.int64)

    start = time.perf_counter()
    for i, img in enumerate(images):
        preds[i], _ = accel.predict(img)
    elapsed = time.perf_counter() - start

    print(f"{len(images)} images in {elapsed:.3f} s ({elapsed / len(images) * 1e6:.0f} us/image incl. Python + DMA)")
    print(f"Accuracy:                     {(preds == labels).mean():.2%}")
    print(f"Matches the PC integer model: {(preds == expected).mean():.2%}")


def run_image(accel, path):
    from PIL import Image, ImageOps
    with Image.open(path) as img:
        img = ImageOps.invert(img.convert("L"))   # same preprocessing as evaluate.py
    if img.size != (28, 28):
        sys.exit(f"Expected a 28x28 image, got {img.size[0]}x{img.size[1]}")
    digit, scores = accel.predict(np.array(img))
    print(f"Predicted digit: {digit}")
    print("Scores:", scores.tolist())


if __name__ == "__main__":
    accel = CnnAccel()
    if len(sys.argv) > 1:
        run_image(accel, sys.argv[1])
    else:
        run_test_set(accel)
