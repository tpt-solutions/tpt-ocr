# tpt-ocr TODO

Source of truth: [spec.txt](spec.txt) (v0.2). Check items off as they're done.

## Decisions (locked)

- **Owner:** TPT Solutions
- **Project license:** dual `MIT OR Apache-2.0` (`LICENSE-MIT`, `LICENSE-APACHE`)
- **Crate dependencies:** MIT, MIT OR Apache-2.0, and other permissive licenses (BSD-2/3, ISC, Zlib, Unlicense, 0BSD). **No Apache-2.0-only crates.**
- **Model weights and datasets:** MIT, BSD, CC0, or public domain only. Own-trained on synthetic data.
- **Scope v1:** Rust library crate `tpt-ocr` plus a small CLI binary. No HTTP service or web UI yet.
- **no_std:** core pipeline is `no_std + alloc`. A `std` feature gates `image`, file loading, and `TractBackend`.
- **Languages v1:** English (Latin alphabet).
- **Clean-room:** implement from papers only. Do not read existing OCR source (Tesseract, PaddleOCR, etc.). Keep a log in [CLEAN_ROOM.md](CLEAN_ROOM.md).
- **Toolchain:** latest stable Rust, edition 2021. GPU available for training.
- **Timeline:** phases in order. Week numbers from the spec are rough estimates, not deadlines.

## Phase 0: Setup and spec cleanup

- [x] Initialize git repository
- [x] Create TODO.md
- [x] Create Cargo library crate `tpt-ocr` (edition 2021, `no_std` default with `std` feature)
- [x] Add `LICENSE-MIT` and `LICENSE-APACHE`; set `license = "MIT OR Apache-2.0"` in Cargo.toml
- [x] Add copyright header: `Copyright (c) 2026 TPT Solutions`
- [x] Add contribution clause to README (dual-license contributions)
- [x] Create [CLEAN_ROOM.md](CLEAN_ROOM.md) log template
- [x] Fix spec.txt: define `OcrImageOwned` (referenced in Phase 1, undefined)
- [x] Fix spec.txt: document the `std` feature split (image, from_file, TractBackend)
- [x] Fix spec.txt: correct the dataset license claim (MJSynth is research-only; verify SynthText and replace)
- [x] Fix spec.txt: complete the dependency table (add serde, log `no_std` config)
- [x] Add `cargo-deny` config (`deny.toml`) to enforce the license allowlist and ban Apache-2.0-only crates
- [x] Add CI workflow: build, test, `cargo deny check`, `no_std` build check

## Phase 1: Skeleton and zero-copy images (spec weeks 1–2)

- [x] Define `OcrImage<'a>` (data, width, height, stride, channels)
- [x] Define `OcrImageOwned`
- [x] Zero-copy sub-region slicing (no allocation during crop)
- [x] Define core traits: `Preprocessor`, `Detector`, `Recognizer`, `PostProcessor`
- [x] Define `TextRegion`, `Document`, `Line`, `OcrError`
- [x] Implement fast grayscale conversion
- [x] Implement Sauvola adaptive thresholding (clean-room, from Sauvola & Pietikäinen 1995)
- [x] Implement `DefaultPreprocessor` (grayscale + binarize)
- [x] Load PNG/JPEG via `image` (behind `std` feature)
- [x] Save binarized output (CLI or test helper)
- [x] Test: crop allocates zero bytes (allocator-counting test)
- [x] **Milestone:** load, binarize, and save an image with zero allocations during cropping

## Phase 2: Detector and classical CV (spec weeks 3–5)

- [x] Projection-profile deskew (preprocessor stage)
- [x] Clean-room Suzuki-Abe contour finding
- [x] Polygon simplification to bounding boxes
- [x] Classical text-blob detector implementing `Detector` (no neural network)
- [x] Clean-room XY-Cut reading-order algorithm
- [x] Test: reading order on multi-column fixtures
- [x] **Milestone:** find text boxes and sort them in reading order, classical CV only

## Phase 3: Inference backend and recognition (spec weeks 6–9)

- [x] Define `TensorBackend` trait and `Tensor` type
- [ ] ~~Implement `TractBackend` (`tract-onnx`)~~ dropped: tract-onnx pulls in Apache-2.0-only crates (`prost`, `minijinja`), which the crate rule bans. `NativeBackend` replaces it.
- [x] Build synthetic text dataset generator (own 5x7 glyph font and word list, no third-party assets). Generates line and page images with labels
- [x] Verify each font and corpus license; record in `DATA_LICENSES.md` (all assets are our own; MJSynth and SynthText excluded)
- [x] Train CRNN recognizer (trained on CPU: no GPU on this machine. 6 epochs on 100k synthetic lines; validation CER 0.0031, exact 0.979 on 2,000 lines)
- [x] Train DB or EAST detector (own DB-style segmentation net, trained on CPU on 6,000 synthetic pages; box F1 0.553 on 500 validation pages, vs 0.232 classical. Not the exact DB or EAST architecture)
- [ ] Export both models to ONNX (dropped with TractBackend). Models export to the `TPTM` format via `native::encode_model` instead (blocked: needs trained models)
- [x] Implement pure-Rust greedy CTC decoder
- [x] Implement `DefaultRecognizer` and `DefaultDetector` (`DefaultDetector` in src/detect/neural.rs; the default recogniser is `CrnnRecognizer` over `NativeBackend`)
- [x] Implement `DefaultPostprocessor` (unicode-normalization, confidence)
- [x] Builder API: `OcrEngine::builder()` as in spec section 7
- [ ] Test: accuracy benchmark on held-out synthetic set and a small real-scan set (synthetic held-out done: CER 0.0031. Real-scan set still missing: no real scans available here. A PIL-font sample page gives garbage output, so generalisation is unproven)
- [ ] **Milestone:** read text accurately from the Phase 2 bounding boxes (synthetic lines: yes. Sample page: no. Blocked on real-scan data and a fix for the domain gap)

## Phase 4: Native backend and optimization (spec weeks 10–12)

- [x] Implement `NativeBackend` (pure-Rust, `no_std` + alloc). Plain loops, no SIMD yet. Uses the `TPTM` model format
- [ ] Quantize CRNN and detector to INT8 (partial: weight-only INT8 storage in TPTM v2. Models are 4x smaller, CER unchanged (0.0031 vs 0.0031). Compute is still f32, so no integer kernels yet. Detector not yet quantized)
- [x] Verify `no_std` build for the core (excluding file I/O)
- [ ] Benchmark NativeBackend (speed, memory) (partial: recogniser 5.6 ms/line and detector 0.25 s/page at 320x320 after the convolution rewrite, from 72 ms and 3.8 s. Memory not measured. No SIMD intrinsics yet)
- [x] CLI binary: `tpt-ocr scan.png --model m.tptm` outputs text (wiring tested with a hand-built model; real output needs a trained model)
- [ ] **Milestone:** runs without std (except file I/O), edge-deployable performance (core builds for bare metal. Desktop speed is now 0.25 s per detector page. Edge performance not measured)

## Review backlog (from 2026-12-22 review)

### Bugs and inconsistencies

- [ ] **CLI end-to-end accuracy gap (main cause found: the detector).** The CER 0.0031 comes from `examples/eval_lines.rs`, which feeds whole line crops straight to the recogniser. The CLI runs `ClassicalDetector`, which splits each synthetic line into about 3.9 regions. Measured on 300 lines of `data/synth_val` with `crnn_final`, joining the recognised pieces gives CER 0.75 (exact 0.04). Widening the horizontal gap helps but not enough: gap 16 gives CER 0.62, gap 40 gives 0.32 with 1.1 regions per line. The neural detector (`models/detector.tptm`) gives CER 0.40, exact 0.31. Both detectors are poor on single-line crops, so the detection stage needs work before the CLI can be trusted
- [x] **Binarization hurt the recogniser (fixed in code).** The recogniser was trained on grayscale, but the engine passed it the Sauvola-binarized image. Same 300 lines: raw grayscale CER 0.0032 (exact 0.977), binarized CER 0.0176 (exact 0.903). `Preprocessor` now returns `Prepared { binary, gray }` (same deskew for both). The detector gets `binary`, the recogniser gets `gray`. A unit test checks the split. The CLI output on lines is not measurably better yet, because the detector still splits them (see above)
- [ ] Make the neural detector the CLI default when a detector model is present. The neural detector is better on the page metric (F1 0.55 vs 0.23) and on single lines (CER 0.40 vs 0.75). Needs a decision on the default
- [x] CLI: `-h`/`--help` prints usage to stdout and exits 0. Missing or invalid arguments still exit 2
- [x] `eval_lines` was missing from the `[[example]]` list, so it built without `std` and broke `--all-targets` (fixed in Cargo.toml)
- [x] Rewrite README: current status, CLI quick start, library example (compiled to check it), model setup, Python tools. The `my_recognizer` placeholder is gone

### Adoption

- [ ] Publish trained models (`crnn`, `detector`, INT8 variant) as versioned GitHub Release assets with SHA-256 checksums. Own-trained, so the licence rules allow it
- [ ] Add `tpt-ocr fetch-model` to download and verify a model
- [x] Add `tools/requirements.txt` and `tools/README.md` covering training, export and eval (commands checked against the scripts)
- [ ] Clean up `models/`: keep one canonical set of models, move checkpoints (`.pt`), `epoch0` and duplicates out
- [ ] `examples/quickstart/`: clone-to-output in three commands, with a sample image and expected output
- [ ] Recipes in `examples/`: batch CLI, library embedding, custom recogniser, fixed-format field reader (serial numbers, meters, labels), train on your own font
- [ ] `cargo generate` template for a project that depends on tpt-ocr
- [ ] Docs: architecture page and a "bring your own model" guide
- [ ] Issue template: "model accuracy on my document" (asks for a sample and the expected output)

### CLI features

- [ ] `--json` output with boxes, confidences and reading order
- [ ] Multiple images, directories, and stdin (`-`)
- [ ] `--version`
- [ ] `--threshold` to flag low-confidence lines
- [ ] Expose detected boxes from the library API, not only text

### Automation and CI

- [x] CI: run `cargo test --all-targets` and clippy `--all-targets` so examples compile
- [x] CI: byte-compile the `tools/` Python scripts (new `python-tools` job)
- [ ] CI: run the `tools/` Python scripts on a small fixture set (only compile is checked so far)
- [x] End-to-end regression fixture: 10 pages with ground truth (`tests/fixtures/regression`, made by `examples/gen_regression`) and the two models (`tests/fixtures/models`, 274 KB). `tests/regression.rs` runs the same engine as the CLI, for both the classical and neural detectors, and checks CER (whitespace removed) against a ratchet. Current CER: classical 0.6312 (limit 0.65), neural 0.3085 (limit 0.33). It runs in the `std` CI jobs. Difference from the plan: it calls the engine directly, not the CLI binary. Limits only go down
- [ ] Regression ratchet: lower the limits as the detector improves. Target: classical CER under 0.05 before the CLI is trusted
- [ ] Release automation (`cargo-dist` or `release-plz`) for prebuilt binaries per platform
- [ ] Benchmark tracking in CI so speed claims can be checked over time
- [ ] Add a `justfile` (or Makefile) with `test`, `eval`, `bench`, `train-quick`, `fetch-model`
- [ ] Dependency update bot (Dependabot or Renovate) for Cargo, with the licence check on each update

### Innovation (proposals, not committed)

- [ ] Constrained CTC decoding: beam search that enforces a regex or charset per field (dates, part numbers)
- [ ] Fine-tune from the user's own font: generate synthetic data from a sample font and adapt the model with one command
- [ ] WASM build of the `no_std` core for in-browser, private OCR (after v1 scope)
- [ ] Tiny edge demo: read meters or 7-segment and 5x7 labels on a microcontroller
- [ ] Confidence-based review queue with per-character confidence

## Ongoing

- [x] Publish README with usage example and license notice
- [ ] Check every new dependency against the license policy before adding it
- [ ] Update CLEAN_ROOM.md for each module implemented
