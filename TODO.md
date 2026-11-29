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
- [ ] Create Cargo library crate `tpt-ocr` (edition 2021, `no_std` default with `std` feature)
- [ ] Add `LICENSE-MIT` and `LICENSE-APACHE`; set `license = "MIT OR Apache-2.0"` in Cargo.toml
- [ ] Add copyright header: `Copyright (c) 2026 TPT Solutions`
- [ ] Add contribution clause to README (dual-license contributions)
- [ ] Create [CLEAN_ROOM.md](CLEAN_ROOM.md) log template
- [ ] Fix spec.txt: define `OcrImageOwned` (referenced in Phase 1, undefined)
- [ ] Fix spec.txt: document the `std` feature split (image, from_file, TractBackend)
- [ ] Fix spec.txt: correct the dataset license claim (MJSynth is research-only; verify SynthText and replace)
- [ ] Fix spec.txt: complete the dependency table (add serde, log `no_std` config)
- [ ] Add `cargo-deny` config (`deny.toml`) to enforce the license allowlist and ban Apache-2.0-only crates
- [ ] Add CI workflow: build, test, `cargo deny check`, `no_std` build check

## Phase 1: Skeleton and zero-copy images (spec weeks 1–2)

- [ ] Define `OcrImage<'a>` (data, width, height, stride, channels)
- [ ] Define `OcrImageOwned`
- [ ] Zero-copy sub-region slicing (no allocation during crop)
- [ ] Define core traits: `Preprocessor`, `Detector`, `Recognizer`, `PostProcessor`
- [ ] Define `TextRegion`, `Document`, `Line`, `OcrError`
- [ ] Implement fast grayscale conversion
- [ ] Implement Sauvola adaptive thresholding (clean-room, from Sauvola & Pietikäinen 1995)
- [ ] Implement `DefaultPreprocessor` (grayscale + binarize)
- [ ] Load PNG/JPEG via `image` (behind `std` feature)
- [ ] Save binarized output (CLI or test helper)
- [ ] Test: crop allocates zero bytes (allocator-counting test)
- [ ] **Milestone:** load, binarize, and save an image with zero allocations during cropping

## Phase 2: Detector and classical CV (spec weeks 3–5)

- [ ] Projection-profile deskew (preprocessor stage)
- [ ] Clean-room Suzuki-Abe contour finding
- [ ] Polygon simplification to bounding boxes
- [ ] Classical text-blob detector implementing `Detector` (no neural network)
- [ ] Clean-room XY-Cut reading-order algorithm
- [ ] Test: reading order on multi-column fixtures
- [ ] **Milestone:** find text boxes and sort them in reading order, classical CV only

## Phase 3: Inference backend and recognition (spec weeks 6–9)

- [ ] Define `TensorBackend` trait and `Tensor` type
- [ ] Implement `TractBackend` (`tract-onnx`, MIT license selected) behind `std` feature
- [ ] Build synthetic text dataset generator (permissively licensed fonts and corpus)
- [ ] Verify each font and corpus license; record in `DATA_LICENSES.md`
- [ ] Train CRNN recognizer on GPU
- [ ] Train DB or EAST detector on GPU (own-trained, same data policy)
- [ ] Export both models to ONNX
- [ ] Implement pure-Rust greedy CTC decoder
- [ ] Implement `DefaultRecognizer` and `DefaultDetector`
- [ ] Implement `DefaultPostprocessor` (unicode-normalization, confidence)
- [ ] Builder API: `OcrEngine::builder()` as in spec section 7
- [ ] Test: accuracy benchmark on held-out synthetic set and a small real-scan set
- [ ] **Milestone:** read text accurately from the Phase 2 bounding boxes

## Phase 4: Native backend and optimization (spec weeks 10–12)

- [ ] Implement `NativeBackend` (pure-Rust, `no_std` + alloc, SIMD matrix ops)
- [ ] Quantize CRNN and detector to INT8
- [ ] Verify `no_std` build for the core (excluding file I/O)
- [ ] Benchmark NativeBackend vs TractBackend (speed, memory)
- [ ] CLI binary: `tpt-ocr scan.png` outputs text
- [ ] **Milestone:** runs without std (except file I/O), edge-deployable performance

## Ongoing

- [ ] Publish README with usage example and license notice
- [ ] Check every new dependency against the license policy before adding it
- [ ] Update CLEAN_ROOM.md for each module implemented
