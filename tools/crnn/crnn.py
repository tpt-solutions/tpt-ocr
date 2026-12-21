# Copyright (c) 2026 TPT Solutions
# SPDX-License-Identifier: MIT OR Apache-2.0
"""CRNN recogniser, and export to the TPTM model format read by NativeBackend.

Every PyTorch layer below maps one-to-one onto a NativeBackend layer, so the
exported file computes the same logits in pure Rust. The network is batch-1
at export time and takes input in [0, 1].

  input [1, 1, 32, W]
  Conv3x3(1->16)  ReLU  MaxPool(2,2)       -> [1, 16, 16, W/2]
  Conv3x3(16->32) ReLU  MaxPool(2,2)       -> [1, 32,  8, W/4]
  Conv3x3(32->64) ReLU  MaxPool(2,1)       -> [1, 64,  4, W/4]
  Conv3x3(64->64) ReLU                      -> [1, 64,  4, W/4]
  MeanOverHeight                            -> [1, 64,  1, W/4]
  Conv(1x5, 64->64) ReLU                    -> [1, 64,  1, W/4]   (temporal context)
  ToSequence                                -> [W/4, 64]
  Linear(64 -> classes)                     -> [W/4, classes]     (class 0 = CTC blank)
"""

import struct
import sys
import os

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tptm_weights import header, weight_bytes, f32_bytes  # noqa: E402

MAGIC = b"TPTM"
VERSION = 1


class CRNN(nn.Module):
    def __init__(self, classes: int):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, 1, 1)
        self.conv2 = nn.Conv2d(16, 32, 3, 1, 1)
        self.conv3 = nn.Conv2d(32, 64, 3, 1, 1)
        self.conv4 = nn.Conv2d(64, 64, 3, 1, 1)
        self.conv5 = nn.Conv2d(64, 64, (1, 5), 1, (0, 2))
        self.fc = nn.Linear(64, classes)
        self.pool2x2 = nn.MaxPool2d((2, 2), (2, 2))
        self.pool2x1 = nn.MaxPool2d((2, 1), (2, 1))

    def forward(self, x):
        # x: [B, 1, 32, W] in [0, 1]. Returns [B, W/4, classes].
        x = self.pool2x2(torch.relu(self.conv1(x)))
        x = self.pool2x2(torch.relu(self.conv2(x)))
        x = self.pool2x1(torch.relu(self.conv3(x)))
        x = torch.relu(self.conv4(x))
        x = x.mean(dim=2, keepdim=True)
        x = torch.relu(self.conv5(x))
        x = x.squeeze(2).transpose(1, 2)
        return self.fc(x)


def export_tptm(model: CRNN, path: str, int8: bool = False) -> None:
    """Writes the model as TPTM: version 1 (f32), or version 2 with INT8 weights (see src/native.rs)."""
    layers = []

    def conv(c: nn.Conv2d, relu: bool = True):
        out_c, in_c, kh, kw = c.weight.shape
        sh, sw = c.stride
        ph, pw = c.padding
        head = struct.pack("<B8I", 1, in_c, out_c, kh, kw, sh, sw, ph, pw)
        layers.append(head + weight_bytes(c.weight, int8) + f32_bytes(c.bias))
        if relu:
            layers.append(b"\x02")

    def pool(p: nn.MaxPool2d):
        kh, kw = p.kernel_size if isinstance(p.kernel_size, tuple) else (p.kernel_size,) * 2
        sh, sw = p.stride if isinstance(p.stride, tuple) else (p.stride,) * 2
        layers.append(struct.pack("<B4I", 3, kh, kw, sh, sw))

    conv(model.conv1); pool(model.pool2x2)
    conv(model.conv2); pool(model.pool2x2)
    conv(model.conv3); pool(model.pool2x1)
    conv(model.conv4)
    layers.append(b"\x04")  # MeanOverHeight
    conv(model.conv5)
    layers.append(b"\x05")  # ToSequence
    fc = model.fc
    out_f, in_f = fc.weight.shape
    layers.append(struct.pack("<B2I", 6, in_f, out_f) + weight_bytes(fc.weight, int8) + f32_bytes(fc.bias))

    with open(path, "wb") as f:
        f.write(header(2 if int8 else 1, len(layers)))
        for blob in layers:
            f.write(blob)
