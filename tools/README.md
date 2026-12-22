# Training and export tools

Python scripts that train the two TPT OCR models and export them to the
`TPTM` format read by the pure-Rust `NativeBackend`.

| Script | Purpose |
|---|---|
| `crnn/train.py` | Train the CRNN text-line recogniser (CTC loss) |
| `crnn/crnn.py` | CRNN network and TPTM export |
| `detector/detector.py` | Train the text-region segmentation network and export its TPTM model |
| `export.py` | Re-export a saved checkpoint, optionally as INT8 |
| `tptm_weights.py` | Shared weight encoding (format versions 1 and 2) |

## Setup

```sh
python -m venv .venv
. .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r tools/requirements.txt
```

Training runs on CPU. A GPU is optional.

## Workflow

Run these from the repository root. Data comes from the Rust generators, so
no third-party images or fonts are needed.

```sh
# 1. Generate synthetic data
cargo run --release --example gen_dataset --features std -- data/synth_train 100000 1
cargo run --release --example gen_dataset --features std -- data/synth_val 2000 2
cargo run --release --example gen_pages   --features std -- data/det_train 6000 1
cargo run --release --example gen_pages   --features std -- data/det_val 500 2

# 2. Train. After every epoch the script saves <out>.pt and exports <out> (TPTM)
python tools/crnn/train.py --data data/synth_train --val data/synth_val \
    --out models/crnn.tptm --epochs 6
python tools/detector/detector.py --data data/det_train --val data/det_val \
    --out models/detector.tptm --epochs 6

# 3. Optional: INT8 weight storage (about 4x smaller, same accuracy so far)
python tools/export.py crnn models/crnn.tptm.pt models/crnn_int8.tptm --int8

# 4. Evaluate with the Rust examples
cargo run --release --example eval_lines --features std -- data/synth_val models/crnn.tptm 2000
cargo run --release --example eval_detect --features std -- data/det_val models/detector.tptm 500
```

Reference numbers from the current models (see [TODO.md](../TODO.md)):

- Recogniser: CER 0.0031, exact match 0.979 on 2,000 synthetic lines
- Detector: box F1 0.553 on 500 synthetic pages

## Notes

- Checkpoints (`*.pt`) and generated data are not committed. `data/` and
  `models/` are gitignored.
- The charset is printable ASCII (`0x20`..`0x7E`). Class 0 is the CTC blank.
  This must match `DEFAULT_CHARSET` in `src/main.rs`.
- Training uses `--max-train N` on the recogniser for a quick smoke run.
