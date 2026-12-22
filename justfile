# Common tasks for tpt-ocr. Install `just` from https://github.com/casey/just
# The test, lint and no_std recipes match the CI jobs in .github/workflows/ci.yml.

default:
    @just --list

# Run the test suite for every feature set
test:
    cargo test --all-targets --no-default-features
    cargo test --all-targets --features std,serde

# End-to-end regression test (CER ratchet), with per-page output
regression:
    cargo test --features std --test regression -- --nocapture

# Clippy for every feature set, warnings are errors
lint:
    cargo clippy --all-targets --no-default-features -- -D warnings
    cargo clippy --all-targets --features std,serde -- -D warnings

# Bare-metal build check of the no_std core
no-std:
    cargo check --no-default-features --target thumbv7em-none-eabihf

# Byte-compile the Python training and export scripts
py-check:
    python -m py_compile tools/export.py tools/tptm_weights.py tools/crnn/*.py tools/detector/*.py

# Smoke test of the Python tools: tiny synthetic data, one epoch each, export (same as CI)
py-smoke:
    sh tools/smoke.sh

# Run the CLI on one image: just scan path/to/image.png [models/crnn.tptm]
scan image model="models/crnn.tptm":
    cargo run -q --release --features std --bin tpt-ocr -- {{image}} --model {{model}}

# Short recogniser training run, for checking the pipeline end to end
train-quick:
    cargo run --release --features std --example gen_dataset -- data/synth_train 5000 1
    cargo run --release --features std --example gen_dataset -- data/synth_val 500 2
    python tools/crnn/train.py --data data/synth_train --val data/synth_val --out models/crnn_quick.tptm --epochs 1 --max-train 5000

# Recogniser on labelled line images: just eval-lines data/synth_val models/crnn.tptm [limit]
eval-lines dataset model="models/crnn.tptm" limit="2000":
    cargo run -q --release --features std --example eval_lines -- {{dataset}} {{model}} {{limit}}

# Detector on labelled pages: just eval-pages data/det_val models/detector.tptm [limit]
eval-pages dataset model limit="500":
    cargo run -q --release --features std --example eval_detect -- {{dataset}} {{model}} {{limit}}

# Speed and accuracy of both models on the synthetic sets (prints ms per line or page)
bench:
    cargo run -q --release --features std --example eval_lines -- data/synth_val models/crnn.tptm 500
    cargo run -q --release --features std --example eval_detect -- data/det_val models/detector.tptm 100
