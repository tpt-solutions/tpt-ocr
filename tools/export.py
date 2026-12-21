# Copyright (c) 2026 TPT Solutions
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Re-export a saved checkpoint as TPTM, optionally with INT8 weights.

Usage:
  python tools/export.py crnn   <checkpoint.pt> <out.tptm> [--int8]
  python tools/export.py detect <checkpoint.pt> <out.tptm> [--int8]
"""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "crnn"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "detector"))


def main():
    kind, ckpt, out = sys.argv[1], sys.argv[2], sys.argv[3]
    int8 = "--int8" in sys.argv
    state = torch.load(ckpt, map_location="cpu")
    if kind == "crnn":
        from crnn import CRNN, export_tptm
        model = CRNN(96)
    elif kind == "detect":
        from detector import Segmenter as CRNN, export_tptm
        model = CRNN()
    else:
        raise SystemExit("kind must be crnn or detect")
    model.load_state_dict(state)
    export_tptm(model.eval(), out, int8=int8)
    print(f"wrote {out} ({os.path.getsize(out)} bytes, {'int8' if int8 else 'f32'})")


if __name__ == "__main__":
    main()
