#!/usr/bin/env sh
# Copyright (c) 2026 TPT Solutions
# SPDX-License-Identifier: MIT OR Apache-2.0
#
# Benchmark for tracking over time: accuracy and speed of the recogniser and the detector
# on a generated synthetic set. Uses the fixture models committed in tests/fixtures/models,
# so it runs in CI, where models/ (gitignored) is empty. Speed numbers depend on the machine,
# so compare them only between runs on the same kind of machine.
#
# Usage (from the repository root): sh tools/bench.sh

set -eu

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

cargo run -q --release --features std --example gen_dataset -- "$work/lines" 500 2
cargo run -q --release --features std --example gen_pages -- "$work/pages" 100 2

echo "recogniser (tests/fixtures/models/crnn_int8.tptm, 500 synthetic lines):"
cargo run -q --release --features std --example eval_lines -- "$work/lines" tests/fixtures/models/crnn_int8.tptm 500
echo "detector (tests/fixtures/models/detector.tptm, 100 synthetic pages):"
cargo run -q --release --features std --example eval_detect -- "$work/pages" tests/fixtures/models/detector.tptm 100
