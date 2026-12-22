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
- [x] ~~Export both models to ONNX~~ dropped with TractBackend. Both models are exported to the `TPTM` format via `native::encode_model` (`crnn.tptm`, `crnn_int8.tptm`, `detector.tptm` in `models/`)
- [x] Implement pure-Rust greedy CTC decoder
- [x] Implement `DefaultRecognizer` and `DefaultDetector` (`DefaultDetector` in src/detect/neural.rs; the default recogniser is `CrnnRecognizer` over `NativeBackend`)
- [x] Implement `DefaultPostprocessor` (unicode-normalization, confidence)
- [x] Builder API: `OcrEngine::builder()` as in spec section 7
- [ ] Test: accuracy benchmark on held-out synthetic set and a small real-scan set (synthetic held-out done: CER 0.0024 after the fine-tune. Real-scan set still missing: no real scans available here. A PIL-font sample page gives garbage output, so generalisation is unproven)
- [ ] **Milestone:** read text accurately from the Phase 2 bounding boxes (synthetic lines: yes. Sample page: no. Blocked on real-scan data and a fix for the domain gap)

## Phase 4: Native backend and optimization (spec weeks 10–12)

- [x] Implement `NativeBackend` (pure-Rust, `no_std` + alloc). Plain loops, no SIMD yet. Uses the `TPTM` model format
- [ ] Quantize CRNN and detector to INT8 (partial: weight-only INT8 storage in TPTM v2. The recogniser is 4x smaller with no CER change. The detector INT8 is 4x smaller (47 KB vs 186 KB), but F1 drops from 0.8376 to 0.8270 on 500 synthetic pages. Not shipped by default: a decision is needed. Compute is still f32, so no integer kernels yet)
- [x] Verify `no_std` build for the core (excluding file I/O)
- [ ] Benchmark NativeBackend (speed, memory) (partial: recogniser 5.6 ms/line and detector 0.25 s/page at 320x320 after the convolution rewrite, from 72 ms and 3.8 s. Memory not measured. No SIMD intrinsics yet)
- [x] CLI binary: `tpt-ocr scan.png --model m.tptm` outputs text (wiring tested with a hand-built model; real output needs a trained model)
- [ ] **Milestone:** runs without std (except file I/O), edge-deployable performance (core builds for bare metal. Desktop speed is now 0.25 s per detector page. Edge performance not measured)

## Review backlog (from 2026-12-22 review)

### Bugs and inconsistencies

- [x] **CLI end-to-end accuracy gap (fixed).** Three causes. (1) The recogniser stretched every detected box to the 32 px input height, which shrank the text. Boxes are now centred and padded at natural scale, as in training. Neural CER fell from 0.4574 to 0.0142. (2) The detectors split each line into pieces. `merge_into_lines` joins pieces on one line (overlap at least half the smaller height, gap at most twice the median height). Classical CER fell from 0.3085 to 0.1596. (3) Crops had no horizontal margin, so edge glyphs were clipped. An 8 px paper margin (`HORIZONTAL_MARGIN`) brings classical CER to 0.0213 and neural CER to 0.0106. Margins from 4 to 12 px give the same result. Remaining: most neural errors (40-page fixture) are on lines with random tokens (`M9`, `X?bR`, `U-x4Nz`) and stray noise glyphs (`Nk`, `'agy`). Dictionary words are almost always exact. Fixing this needs more training on random-token lines (a retrain, hours on CPU, replaces the models). One-character errors such as `beeO`, and the first 10-page fixture was too small to trust (about 300 characters). The 40-page fixture has about 1,200
- [x] **Binarization hurt the recogniser (fixed in code).** The recogniser was trained on grayscale, but the engine passed it the Sauvola-binarized image. Same 300 lines: raw grayscale CER 0.0032 (exact 0.977), binarized CER 0.0176 (exact 0.903). `Preprocessor` now returns `Prepared { binary, gray }` (same deskew for both). The detector gets `binary`, the recogniser gets `gray`. A unit test checks the split. The CLI output on lines is not measurably better yet, because the detector still splits them (see above)
- [x] Neural detector is the CLI default. Without `--detector`, the CLI loads `detector.tptm` from the same directory as `--model`, and exits 1 with a message if it is missing. `--detector classical` opts out. The neural detector is better on the page metric (F1 0.55 vs 0.23) and on single lines (CER 0.40 vs 0.75). The library default (`ClassicalDetector`) is unchanged
- [x] CLI: `-h`/`--help` prints usage to stdout and exits 0. Missing or invalid arguments still exit 2
- [x] `eval_lines` was missing from the `[[example]]` list, so it built without `std` and broke `--all-targets` (fixed in Cargo.toml)
- [x] Rewrite README: current status, CLI quick start, library example (compiled to check it), model setup, Python tools. The `my_recognizer` placeholder is gone

### Adoption

- [ ] Publish trained models (`crnn`, `detector`, INT8 variant) as versioned GitHub Release assets with SHA-256 checksums. Own-trained, so the licence rules allow it. Release notes and `SHA256SUMS` are drafted for the promoted recogniser; the GitHub release itself is not created yet
- [x] Add `tpt-ocr fetch-model` to download and verify a model (`src/fetch.rs`). Uses the system `curl` for the download, because the TLS crates that would otherwise be needed bring in CDLA-licensed root certificates, which the licence policy does not allow. SHA-256 via `sha2`. Tested against a `file://` release folder. Not yet tried against a published GitHub release
- [x] Add `tools/requirements.txt` and `tools/README.md` covering training, export and eval (commands checked against the scripts)
- [x] Clean up `models/`: canonical set is `crnn.tptm` (fine-tuned f32), `crnn_int8.tptm` (same bytes as the fixture) and `detector.tptm`. Checkpoints, logs and superseded models are in `models/archive/` (nothing deleted). No `epoch0` file existed
- [x] `examples/quickstart/`: sample page, recorded output and the ground truth. Output re-recorded after the mixed-data fine-tune: three of four lines match; `its great part` now reads `its greatpart` (known trade-off, see the release notes)
- [ ] Recipes in `examples/`: partial. Done: batch CLI, library embedding (`examples/recipes/embed.rs`), custom recogniser (`custom_recognizer.rs`), fixed-format field reader (`field_reader.rs`). Not done: train on your own font (the generator has only its built-in 5x7 font, so this needs a new rendering path)
- [x] `cargo generate` template for a project that depends on tpt-ocr (`templates/project`: `cargo generate --git https://github.com/tpt-solutions/tpt-ocr --subfolder templates/project`). Checked by filling in the name and building; `cargo generate` itself was not run here. The dependency is a git URL until a release exists
- [x] Docs: architecture page (`docs/architecture.md`) and a "bring your own model" guide (`docs/bring-your-own-model.md`). `cargo generate` template still open
- [x] Issue template: "model accuracy on my document" (`.github/ISSUE_TEMPLATE/model-accuracy.yml`, asks for a sample and the expected output)

### CLI features

- [x] `--json` output: an array of `text`, `confidence` and pixel box (`x`, `y`, `width`, `height`), in reading order
- [x] Multiple images, directories (every PNG or JPEG in them, sorted), and stdin (`-`). With several inputs, text lines start with the input name and a tab, and JSON objects get a `file` key. A failing input is reported and the rest still run. Exit code is 1 if any failed
- [x] `--version`
- [x] `--threshold` to flag low-confidence lines (text: `[0.42 LOW]`; JSON: `low_confidence`. Exit code unchanged)
- [x] Expose detected boxes from the library API, not only text (`OcrEngine::detect`, returns `TextRegion`s in pixel coordinates)

### Automation and CI

- [x] CI: run `cargo test --all-targets` and clippy `--all-targets` so examples compile
- [x] CI: byte-compile the `tools/` Python scripts (new `python-tools` job)
- [x] CI: run the `tools/` Python scripts end to end on a tiny generated set (`tools/smoke.sh`: data, one epoch each, f32 and INT8 export; also `just py-smoke`). Checks that the pipeline runs, not accuracy
- [x] End-to-end regression fixture: 40 pages with ground truth (`tests/fixtures/regression`, made by `examples/gen_regression`, about 1 MB) and the two models (`tests/fixtures/models`, 274 KB). `tests/regression.rs` runs the same engine as the CLI, for both the classical and neural detectors, and checks CER (whitespace removed) against a ratchet. Current CER on the 40-page fixture: classical 0.0231 (limit 0.025), neural 0.0192 (limit 0.020). It runs in the `std` CI jobs. Difference from the plan: it calls the engine directly, not the CLI binary. Limits only go down
- [ ] Regression ratchet: lower the limits as the detectors improve. Current limits: neural 0.020, classical 0.025 (40-page fixture, about 1,200 characters, mixed-data recogniser; measured 0.0192 and 0.0231)
- [ ] Release automation (`cargo-dist` or `release-plz`) for prebuilt binaries per platform
- [x] Benchmark tracking in CI so speed claims can be checked over time. `tools/bench.sh` runs on master pushes: summary in the job page, artifact `bench-<sha>`. Hosted runners are noisy, so compare speed only roughly
- [x] Add a `justfile` with `test`, `regression`, `lint`, `no-std`, `py-check`, `scan`, `train-quick` (not yet run: `just` is not installed here, but each recipe is a command already verified). `eval-lines` and `eval-pages` added (both run). `bench` added (runs both evals; ran fine: recogniser 5.84 ms/line, CER 0.0033; detector F1 0.851 on 100 pages, 243 ms/page). `fetch-model` is a CLI subcommand, not a just recipe
- [x] Dependency update bot: Dependabot for Cargo and GitHub Actions (`.github/dependabot.yml`). The licence check is `cargo deny` in CI, which runs on every PR, so each update is checked

### Innovation (proposals, not committed)

- [ ] Constrained CTC decoding: beam search that enforces a regex or charset per field (dates, part numbers)
- [ ] Fine-tune from the user's own font: generate synthetic data from a sample font and adapt the model with one command
- [ ] WASM build of the `no_std` core for in-browser, private OCR (after v1 scope)
- [ ] Tiny edge demo: read meters or 7-segment and 5x7 labels on a microcontroller
- [ ] Confidence-based review queue with per-character confidence

### Results

- [x] Recogniser fine-tune: three epochs from the committed checkpoint, lr 3e-4, on 100k new synthetic lines (seed 3), `tools/crnn/train.py --init`. Synthetic val CER 0.0031 -> 0.0024 (exact 0.9775 -> 0.9815). 40-page fixture: classical 0.0284 -> 0.0254, neural 0.0223 -> 0.0161. Fixture model replaced with the INT8 export. Random-token errors not yet checked one by one

- [x] Random-token retrain, measured, and promoted. `crnn_mix` is now `models/crnn.tptm` (previous files in `models/archive/`). `gen_dataset ... tokens` makes token-heavy lines (about half the parts are random tokens). Candidates are in `models/` (not committed): `crnn_tok` (60k token lines, 3 epochs from `crnn_ft`): token set CER 0.0176 -> 0.0092, 40-page neural 0.0161 -> 0.0192. `crnn_mix` (30k normal + 60k token lines, 2 epochs): token set CER 0.0102 (exact 0.913), standard synthetic val 0.0024 -> 0.0019, 40-page classical 0.0254 -> 0.0231, 40-page neural 0.0161 -> 0.0192 (still under the 0.020 limit). Decision: promoted (see the next entry)

- [x] Missing spaces after the mixed-data fine-tune. The fixture's spaced CER was 0.0288 (neural), against 0.0199 for the previous model. Added a decoder bias on the space class (`recognize::SPACE_BIAS` = 2.0, tuned on the synthetic validation set, not the fixture). Spaced CER is now neural 0.0233, classical 0.0329. The regression test gates the spaced CER (limits 0.025 and 0.035). Still open: the spaced gap to the previous model, which is most of the neural difference now

## Ongoing

- [x] Publish README with usage example and license notice
- [ ] Check every new dependency against the license policy before adding it
- [ ] Update CLEAN_ROOM.md for each module implemented

