#!/usr/bin/env sh
# Copyright (c) 2026 TPT Solutions
# SPDX-License-Identifier: MIT OR Apache-2.0
#
# Smoke test for the Python tools. Generates a tiny synthetic set, trains both models for one
# epoch, exports them (f32 and INT8), and checks that every output file exists and is not empty.
# It proves the pipeline runs end to end. It does not measure accuracy.
#
# Usage (from the repository root, with tools/requirements.txt installed): sh tools/smoke.sh

set -eu

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

cargo run -q --release --features std --example gen_dataset -- "$work/lines" 200 1
cargo run -q --release --features std --example gen_dataset -- "$work/lines_val" 50 2
cargo run -q --release --features std --example gen_pages -- "$work/pages" 20 1
cargo run -q --release --features std --example gen_pages -- "$work/pages_val" 10 2

python tools/crnn/train.py --data "$work/lines" --val "$work/lines_val" \
    --out "$work/crnn.tptm" --epochs 1 --threads 2
python tools/detector/detector.py --data "$work/pages" --val "$work/pages_val" \
    --out "$work/detector.tptm" --epochs 1 --threads 2

python tools/export.py crnn "$work/crnn.tptm.pt" "$work/crnn_int8.tptm" --int8
python tools/export.py detect "$work/detector.tptm.pt" "$work/detector_int8.tptm" --int8

for f in crnn.tptm detector.tptm crnn_int8.tptm detector_int8.tptm; do
    if [ ! -s "$work/$f" ]; then
        echo "smoke test failed: $f is missing or empty" >&2
        exit 1
    fi
done
echo "smoke test passed"
