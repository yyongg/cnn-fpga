"""4-bit quantized CNN for MNIST (Brevitas)."""

import brevitas.nn as qnn
from torch import nn


def conv_block(ic, oc, bits):
    return [qnn.QuantConv2d(ic, oc, 3, bias=False, weight_bit_width=bits), nn.BatchNorm2d(oc),
            qnn.QuantReLU(bit_width=bits)]


class QuantMNIST(nn.Module):
    def __init__(self, bits=4):
        super().__init__()
        self.net = nn.Sequential(
            qnn.QuantIdentity(bit_width=8),
            *conv_block(1, 16, bits),       # 16x26x26
            *conv_block(16, 16, bits),      # 16x24x24
            nn.MaxPool2d(2),                # 16x12x12
            *conv_block(16, 32, bits),      # 32x10x10
            *conv_block(32, 32, bits),      # 32x8x8
            nn.MaxPool2d(2),                # 32x4x4
            nn.Flatten(),
            qnn.QuantLinear(32 * 4 * 4, 10, bias=False, weight_bit_width=bits),
        )

    def forward(self, x):
        return self.net(x)
