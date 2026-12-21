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

## Ongoing

- [x] Publish README with usage example and license notice
- [ ] Check every new dependency against the license policy before adding it
- [ ] Update CLEAN_ROOM.md for each module implemented
