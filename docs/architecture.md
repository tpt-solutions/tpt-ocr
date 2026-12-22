Written for: developers who want to understand, extend or embed tpt-ocr.

# Architecture

tpt-ocr runs four stages in order. Each stage is a trait, so you can replace any of them.
The core is `no_std` with `alloc`. File loading and the `image` crate integration are behind the
`std` feature.

```
image ──► 1. Preprocessor ──► 2. Detector ──► 3. Recognizer ──► 4. PostProcessor ──► Document
          binary + gray       boxes           text per box       reading order,
                                                                   cleanup
```

## Data flow

| Stage | Trait | Default | Input | Output |
|---|---|---|---|---|
| 1. Preprocess | `Preprocessor` | `DefaultPreprocessor` | image | `Prepared { binary, gray }` |
| 2. Detect | `Detector` | `ClassicalDetector` (library) or `DefaultDetector` (CLI) | binary image | `TextRegion`s |
| 3. Recognise | `Recognizer` | `CrnnRecognizer` over `NativeBackend` | gray image, regions | `Line`s |
| 4. Post-process | `PostProcessor` | `DefaultPostprocessor` | `Line`s | `Document` |

`OcrEngine::process` runs all four stages. `OcrEngine::detect` runs only stages 1 and 2.

The detector sees the binarised image, and the recogniser sees the grayscale image. The
recogniser was trained on grayscale, and passing it binarised input raised the error rate
(see [TODO.md](../TODO.md)). Both images have the same geometry, so the detector's boxes apply
to either.

## Stage details

**1. Preprocessing** (`src/preprocess/`). Grayscale conversion, Sauvola adaptive
thresholding (Sauvola and Pietikäinen, 1995), and deskew by projection profile. The output
holds both the binary and the grayscale image.

**2. Detection** (`src/detect/`). Two detectors:

- `ClassicalDetector` joins nearby ink into blobs with morphological closing, then traces
  each blob's outline with Suzuki-Abe contour finding and simplifies it. No neural network.
- `DefaultDetector` runs a segmentation network that outputs a per-pixel text probability
  map, in the style of DB (Liao et al., 2020). The map is thresholded and traced with the
  same contour code. Our network is a DB-style design trained on our own synthetic pages. It
  is not the published DB or EAST architecture.

The CLI uses the neural detector by default. It loads `detector.tptm` from the directory of
`--model`. `--detector classical` selects the classical detector.

**3. Recognition** (`src/recognize/`, `src/native.rs`, `src/ctc.rs`). Each region is centred
and padded to 32 pixels high at its natural scale (the width is capped), with an 8-pixel margin on
each side. Scaling a region to the input height shrinks the text, which was a large error source.
The network is a CRNN: convolution, ReLU and max-pooling, mean over height, then a linear
layer per time step. The output is `[T, C]` logits. Greedy CTC decoding takes the best class
at each step, merges repeats, and drops blanks. Class 0 is the blank, and class `k` is
`charset[k - 1]`.

The space class gets a small logit bias (`SPACE_BIAS`) before decoding. This recovers spaces
between words that the model had started to drop.

`NativeBackend` is a pure-Rust inference engine for the layers above. It reads models in the
`TPTM` format: a header with the magic `TPTM`, a version (1 for f32 weights, 2 for INT8 weight
storage), and then the layers in order. Batch size is 1.

**4. Post-processing** (`src/postprocess.rs`). Unicode normalisation, text cleanup, and
reading order. Reading order uses recursive XY-cut (Nagy and Seth, 1984; `src/layout.rs`):
split the page at the widest horizontal gap, otherwise at a vertical gap, and repeat.

## Crate layout

| Path | Contents |
|---|---|
| `src/lib.rs` | Public re-exports |
| `src/engine.rs` | `OcrEngine` and its builder |
| `src/traits.rs` | The four stage traits and `Prepared` |
| `src/image.rs` | `OcrImage` (borrowed, zero-copy crops) and `OcrImageOwned` |
| `src/types.rs` | `Rect`, `TextRegion`, `Line`, `Document` |
| `src/synth/` | Synthetic text and page renderer (used by the examples and tests) |
| `src/main.rs` | The `tpt-ocr` CLI (`std` feature) |
| `examples/` | Dataset generators, evaluation, and [recipes](../examples/recipes/README.md) |
| `tools/` | Python training and export ([tools/README.md](../tools/README.md)) |
| `tests/` | Unit and integration tests; `tests/regression.rs` is the end-to-end CER ratchet |

## Features

- default (none): the `no_std + alloc` core, with `NativeBackend`, the classical detector, the
  recogniser and the post-processor.
- `std`: file loading, the `image` crate, and the CLI.
- `serde`: serialisation for the output types.

## Where to change things

- A new recogniser or detector: implement the trait and pass it to the builder. See
  [examples/recipes/custom_recognizer.rs](../examples/recipes/custom_recognizer.rs).
- A different alphabet: the charset must match the model's classes. See
  [bring-your-own-model.md](bring-your-own-model.md).
- A new inference layer: add it to `native.rs`, with the same encoding in
  `tools/tptm_weights.py`.
