# tpt-ocr

A modular, pure-Rust OCR engine from TPT Solutions. The core pipeline is
`no_std + alloc`. The optional `std` feature adds file I/O.

Status: early development. Phases 1 and 2 (preprocessing, classical detection,
reading order) are implemented. The neural recognizer needs trained weights,
which are not yet available. See [TODO.md](TODO.md) and [spec.txt](spec.txt).

## Pipeline

```
image → Preprocessor → Detector → Recognizer → PostProcessor → Document
        (grayscale,     (text      (CRNN +       (reading order,
         Sauvola,        blobs)     CTC)          NFC cleanup)
         deskew)
```

Each stage is a trait. Replace any stage without changing the others.

## Usage

The classical stages run today. Use a recognizer that implements
`tpt_ocr::Recognizer` (for example `CrnnRecognizer` over a `TensorBackend`
once a model is available):

```rust
use tpt_ocr::{
    ClassicalDetector, DefaultPostprocessor, DefaultPreprocessor, OcrEngine, OcrImageOwned,
};

let engine = OcrEngine::builder()
    .with_preprocessor(DefaultPreprocessor::new())
    .with_detector(ClassicalDetector::default())
    .with_recognizer(my_recognizer)            // any `impl tpt_ocr::Recognizer`
    .with_post_processor(DefaultPostprocessor::new())
    .build()?;

let image = OcrImageOwned::from_file("scan.png")?;   // requires the `std` feature
for line in engine.process(&image.view())?.lines() {
    println!("[{:.2}] {}", line.confidence, line.text);
}
```

Cropping never allocates. `OcrImage::sub_image` returns a view over the parent buffer.

### Features

| Feature | Default | Adds |
|---|---|---|
| `std` | no | PNG/JPEG loading and saving (`image` crate) |
| `serde` | no | `Serialize`/`Deserialize` for output types |

### Binarize an image

```sh
cargo run --example binarize --features std -- scan.png binarized.png
```

## Building

```sh
cargo test                       # no_std core
cargo test --features std,serde  # everything
cargo check --no-default-features --target thumbv7em-none-eabihf   # bare-metal check
```

## Licence

Copyright (c) 2026 TPT Solutions.

This project is licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or <https://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or <https://opensource.org/licenses/MIT>)

at your option.

### Contributions

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in this work by you, as defined in the Apache-2.0 licence, shall be
dual licensed as above, without any additional terms or conditions.

Dependencies must be MIT, dual MIT/Apache-2.0, or another permissive licence.
Apache-2.0-only crates are not accepted. `cargo deny check` enforces this.
Implementations follow published papers only. See [CLEAN_ROOM.md](CLEAN_ROOM.md).
