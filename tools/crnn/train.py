# Copyright (c) 2026 TPT Solutions
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Train the CRNN on synthetic lines produced by examples/gen_dataset.

Usage:
  python tools/crnn/train.py --data data/synth_train --val data/synth_val \
      --out models/crnn.tptm --epochs 8

Labels are read from <data>/labels.tsv. The charset is the printable ASCII
range 0x20..0x7E, in code order. Class k (k >= 1) is chr(0x1F + k), and
class 0 is the CTC blank. This matches CHARSET in src/main.rs.
"""

import argparse
import csv
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from crnn import CRNN, export_tptm

CHARSET = "".join(chr(c) for c in range(0x20, 0x7F))
CHAR_TO_CLASS = {c: i + 1 for i, c in enumerate(CHARSET)}
CLASSES = len(CHARSET) + 1


def load_labels(data_dir):
    rows = []
    with open(os.path.join(data_dir, "labels.tsv"), encoding="utf-8") as f:
        for name, text in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            rows.append((os.path.join(data_dir, "images", name), text))
    return rows


def load_image(path):
    img = Image.open(path).convert("L")
    return np.asarray(img, dtype=np.uint8)


def make_batch(items):
    """Pads a list of (array, text) to the widest width, using paper (255)."""
    width = max(a.shape[1] for a, _ in items)
    width = (width + 3) // 4 * 4
    x = np.full((len(items), 1, 32, width), 255, dtype=np.uint8)
    targets, lengths, texts = [], [], []
    for i, (a, text) in enumerate(items):
        x[i, 0, :, : a.shape[1]] = a
        lengths.append(a.shape[1] // 4)  # time steps for this sample
        targets.extend(CHAR_TO_CLASS[c] for c in text)
        texts.append(text)
    x = torch.from_numpy(x).float() / 255.0
    return x, torch.tensor(targets, dtype=torch.long), torch.tensor([len(t) for t in texts]), torch.tensor(lengths), texts


def batches(rows, batch_size, shuffle, rng):
    """Groups rows by width so padding stays small. Batch order is shuffled."""
    items = []
    for path, text in rows:
        items.append((path, text))
    # Width is only known after loading, so bucket by label length (a good proxy here).
    order = sorted(range(len(items)), key=lambda i: len(items[i][1]) + (rng.random() if shuffle else 0))
    chunks = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    if shuffle:
        rng.shuffle(chunks)
    return chunks


def greedy(logits):
    """Greedy CTC decode of [T, C] logits to text."""
    best = logits.argmax(-1).tolist()
    out, prev = [], None
    for k in best:
        if k != prev and k != 0:
            out.append(CHARSET[k - 1])
        prev = k
    return "".join(out)


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


@torch.no_grad()
def evaluate(model, rows, batch_size=128, limit=2000):
    model.eval()
    rows = rows[:limit]
    errors, chars = 0, 0
    exact = 0
    for chunk in batches(rows, batch_size, False, None):
        items = [(load_image(rows[i][0]), rows[i][1]) for i in chunk]
        x, _, _, _, texts = make_batch(items)
        logits = model(x)
        for b, text in enumerate(texts):
            hyp = greedy(logits[b, : items[b][0].shape[1] // 4])
            errors += edit_distance(hyp, text)
            chars += len(text)
            exact += hyp == text
    model.train()
    return errors / max(chars, 1), exact / max(len(rows), 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--val", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    p.add_argument("--max-train", type=int, default=0, help="use only the first N training lines (0 = all)")
    p.add_argument("--init", default="", help="start from this checkpoint (.pt) instead of random weights")
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    rng = random.Random(0)

    train_rows = load_labels(args.data)
    if args.max_train:
        train_rows = train_rows[: args.max_train]
    val_rows = load_labels(args.val)
    print(f"train {len(train_rows)} lines, val {len(val_rows)} lines, {CLASSES} classes", flush=True)

    model = CRNN(CLASSES)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location="cpu"))
        print(f"initialised from {args.init}", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    total_steps = args.epochs * ((len(train_rows) + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    for epoch in range(args.epochs):
        t0 = time.time()
        running, n = 0.0, 0
        for step, chunk in enumerate(batches(train_rows, args.batch, True, rng)):
            items = [(load_image(train_rows[i][0]), train_rows[i][1]) for i in chunk]
            # Drop samples whose time steps cannot hold their label.
            items = [it for it in items if it[0].shape[1] // 4 >= len(it[1])]
            if not items:
                continue
            x, targets, tlens, ilens, _ = make_batch(items)
            logits = model(x)  # [B, T, C]
            log_probs = F.log_softmax(logits, -1).transpose(0, 1)  # [T, B, C]
            loss = ctc(log_probs, targets, ilens, tlens)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if sched.last_epoch < total_steps - 1:
                sched.step()
            running += loss.item()
            n += 1
            if step % 200 == 0:
                print(f"epoch {epoch} step {step} loss {running / n:.4f}", flush=True)
        cer, acc = evaluate(model, val_rows)
        print(f"epoch {epoch} done in {time.time() - t0:.0f}s, train loss {running / max(n, 1):.4f}, "
              f"val CER {cer:.4f}, val exact {acc:.4f}", flush=True)
        torch.save(model.state_dict(), args.out + ".pt")
        export_tptm(model.eval(), args.out)
        model.train()
    print(f"exported {args.out}", flush=True)


if __name__ == "__main__":
    main()
