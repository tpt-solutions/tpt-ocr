# Copyright (c) 2026 TPT Solutions
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Weight encoding shared by the TPTM exporters (version 1: f32, version 2: INT8 option)."""

import struct

import numpy as np


def f32_bytes(t) -> bytes:
    return t.detach().cpu().contiguous().numpy().astype("<f4").tobytes()


def weight_bytes(t, int8: bool) -> bytes:
    """A weight tensor. With int8, a dtype byte 1, a per-tensor f32 scale, then one signed byte per value."""
    if not int8:
        return f32_bytes(t)
    w = t.detach().cpu().contiguous().numpy().astype(np.float32).ravel()
    peak = float(np.max(np.abs(w))) if w.size else 0.0
    scale = peak / 127.0 if peak > 0 else 1.0
    q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
    return b"\x01" + struct.pack("<f", scale) + q.tobytes()


def header(version: int, layer_count: int) -> bytes:
    return b"TPTM" + struct.pack("<II", version, layer_count)
