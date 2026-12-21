# Copyright (c) 2026 TPT Solutions
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Text-region segmentation network, trained on synthetic pages.

The network outputs a per-pixel text probability map, the same idea as the
probability map in DB (Liao et al., 2020). Regions are then found by
thresholding and tracing (see DefaultDetector in src/detect/neural.rs).

  input  [1, 1, 320, 320]   binarised page, ink 0 / paper 1 (value / 255)
  Conv3x3(1->16)  ReLU   MaxPool2       -> 160
  Conv3x3(16->32) ReLU   MaxPool2       ->  80
  Conv3x3(32->64) ReLU   Upsample2x     -> 160
  Conv3x3(64->32) ReLU   Upsample2x     -> 320
  Conv3x3(32->16) ReLU
  Conv1x1(16->1)                        -> logits
  Sigmoid                               -> probabilities (export only)

Every layer is a NativeBackend layer, so the exported TPTM file runs in pure Rust.
Training uses BCE on the logits, so the Sigmoid is applied only at export.
"""

import argparse
import csv
import os
import random
import struct
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tptm_weights import header, weight_bytes, f32_bytes  # noqa: E402

MAGIC = b"TPTM"
VERSION = 1
PAGE = 320


class Segmenter(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, 1, 1)
        self.conv2 = nn.Conv2d(16, 32, 3, 1, 1)
        self.conv3 = nn.Conv2d(32, 64, 3, 1, 1)
        self.conv4 = nn.Conv2d(64, 32, 3, 1, 1)
        self.conv5 = nn.Conv2d(32, 16, 3, 1, 1)
        self.conv6 = nn.Conv2d(16, 1, 1, 1, 0)
        self.pool = nn.MaxPool2d(2, 2)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = self.up(torch.relu(self.conv3(x)))
        x = self.up(torch.relu(self.conv4(x)))
        x = torch.relu(self.conv5(x))
        return self.conv6(x)  # logits


def export_tptm(model: Segmenter, path: str, int8: bool = False) -> None:
    layers = []

    def conv(c: nn.Conv2d):
        out_c, in_c, kh, kw = c.weight.shape
        sh, sw = c.stride
        ph, pw = c.padding
        layers.append(struct.pack("<B8I", 1, in_c, out_c, kh, kw, sh, sw, ph, pw)
                      + weight_bytes(c.weight, int8) + f32_bytes(c.bias))

    conv(model.conv1); layers.append(b"\x02"); layers.append(struct.pack("<B4I", 3, 2, 2, 2, 2))
    conv(model.conv2); layers.append(b"\x02"); layers.append(struct.pack("<B4I", 3, 2, 2, 2, 2))
    conv(model.conv3); layers.append(b"\x02"); layers.append(b"\x07")
    conv(model.conv4); layers.append(b"\x02"); layers.append(b"\x07")
    conv(model.conv5); layers.append(b"\x02")
    conv(model.conv6)
    layers.append(b"\x08")  # Sigmoid

    with open(path, "wb") as f:
        f.write(header(2 if int8 else 1, len(layers)))
        for blob in layers:
            f.write(blob)


def load_pages(data_dir):
    rows = []
    with open(os.path.join(data_dir, "labels.tsv"), encoding="utf-8") as f:
        for name, boxes in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            rects = [tuple(int(v) for v in b.split(",")) for b in boxes.split(";") if b]
            rows.append((os.path.join(data_dir, "images", name), rects))
    return rows


def make_target(rects):
    mask = np.zeros((PAGE, PAGE), dtype=np.float32)
    for x, y, w, h in rects:
        mask[y : y + h, x : x + w] = 1.0
    return mask


def load_batch(rows):
    xs, ys = [], []
    for path, rects in rows:
        img = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
        xs.append(img)
        ys.append(make_target(rects))
    x = torch.from_numpy(np.stack(xs))[:, None]
    y = torch.from_numpy(np.stack(ys))[:, None]
    return x, y


@torch.no_grad()
def evaluate(model, rows, batch=16):
    """Pixel-level precision, recall, and F1 of the thresholded map."""
    model.eval()
    tp = fp = fn = 0
    for i in range(0, len(rows), batch):
        x, y = load_batch(rows[i : i + batch])
        pred = torch.sigmoid(model(x)) > 0.5
        gt = y > 0.5
        tp += (pred & gt).sum().item()
        fp += (pred & ~gt).sum().item()
        fn += (~pred & gt).sum().item()
    model.train()
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return precision, recall, f1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--val", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    rng = random.Random(0)

    train_rows = load_pages(args.data)
    val_rows = load_pages(args.val)
    print(f"train {len(train_rows)} pages, val {len(val_rows)} pages", flush=True)

    model = Segmenter()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(2.0))
    steps_per_epoch = (len(train_rows) + args.batch - 1) // args.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    for epoch in range(args.epochs):
        t0 = time.time()
        rng.shuffle(train_rows)
        running, n = 0.0, 0
        for step in range(steps_per_epoch):
            rows = train_rows[step * args.batch : (step + 1) * args.batch]
            x, y = load_batch(rows)
            loss = loss_fn(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if sched.last_epoch < args.epochs * steps_per_epoch - 1:
                sched.step()
            running += loss.item()
            n += 1
            if step % 100 == 0:
                print(f"epoch {epoch} step {step} loss {running / n:.4f}", flush=True)
        prec, rec, f1 = evaluate(model, val_rows[:200])
        print(f"epoch {epoch} done in {time.time() - t0:.0f}s, loss {running / max(n, 1):.4f}, "
              f"val pixel P {prec:.4f} R {rec:.4f} F1 {f1:.4f}", flush=True)
        torch.save(model.state_dict(), args.out + ".pt")
        export_tptm(model.eval(), args.out)
        model.train()
    print(f"exported {args.out}", flush=True)


if __name__ == "__main__":
    main()
