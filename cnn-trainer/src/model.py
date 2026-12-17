"""Quantized CNN model definition (Brevitas)."""

import brevitas.nn as qnn
from torch import nn


class QuantMNIST(nn.Module):
    """Quantized four-conv CNN for 28x28 grayscale MNIST digits (10 classes).

    Follows FINN's CNV pattern: bias-free quantized convs with BatchNorm and
    quantized ReLU, which export_hw.py folds into integer thresholds for the
    hardware accelerator. Weights and
    activations use w_bits / a_bits; the input is quantized to 8 bits.
    """

    def __init__(self, w_bits=4, a_bits=4):
        super().__init__()
        self.net = nn.Sequential(
            qnn.QuantIdentity(bit_width=8),                                   # quantize input
            qnn.QuantConv2d(1, 16, 3, bias=False, weight_bit_width=w_bits),   # -> 16x26x26
            nn.BatchNorm2d(16),
            qnn.QuantReLU(bit_width=a_bits),
            qnn.QuantConv2d(16, 16, 3, bias=False, weight_bit_width=w_bits),  # -> 16x24x24
            nn.BatchNorm2d(16),
            qnn.QuantReLU(bit_width=a_bits),
            nn.MaxPool2d(2),                                                  # -> 16x12x12
            qnn.QuantConv2d(16, 32, 3, bias=False, weight_bit_width=w_bits),  # -> 32x10x10
            nn.BatchNorm2d(32),
            qnn.QuantReLU(bit_width=a_bits),
            qnn.QuantConv2d(32, 32, 3, bias=False, weight_bit_width=w_bits),  # -> 32x8x8
            nn.BatchNorm2d(32),
            qnn.QuantReLU(bit_width=a_bits),
            nn.MaxPool2d(2),                                                  # -> 32x4x4
            nn.Flatten(),
            qnn.QuantLinear(32 * 4 * 4, 10, bias=False, weight_bit_width=w_bits),
        )

    def forward(self, x):
        """Return class logits for a batch of images of shape (N, 1, 28, 28)."""
        return self.net(x)
