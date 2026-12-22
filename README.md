# tpt-ocr

A modular, pure-Rust OCR engine from TPT Solutions. The core pipeline is
`no_std + alloc`. The optional `std` feature adds file I/O and the CLI.

**Status: early development.** The recogniser and detector are trained and
run in pure Rust. End-to-end accuracy on whole pages is not yet good: the
detection stage splits text lines, so the CLI output is weaker than the
recogniser's own numbers. See [TODO.md](TODO.md) for the open issues.

## Pipeline

```
image → Preprocessor → Detector → Recognizer → PostProcessor → Document
        (grayscale,     (text      (CRNN +       (reading order,
         Sauvola,        blobs)     CTC)          NFC cleanup)
         deskew)
```

Each stage is a trait, so you can replace any stage without changing the others.

## Quick start

No trained model is published yet, so you need a `.tptm` model file. Either
train one (see [tools/README.md](tools/README.md)) or use the models from your
own training run.

```sh
cargo build --release --features std
target/release/tpt-ocr scan.png --model models/crnn.tptm
```

The neural detector is the default. The CLI loads `detector.tptm` from the same
directory as `--model`, so `models/crnn.tptm` also needs `models/detector.tptm`.
Each detected line prints as `[confidence] text`. [examples/quickstart](examples/quickstart/README.md)
runs the same steps on a sample page with the committed models.

To use a detector model from elsewhere, or the classical detector instead:

```sh
target/release/tpt-ocr scan.png --model models/crnn.tptm --detector path/to/detector.tptm
target/release/tpt-ocr scan.png --model models/crnn.tptm --detector classical
```

| Option | Default | Meaning |
|---|---|---|
| `--model <file>` | required | Recogniser model (`.tptm`) |
| `--detector <file\|classical>` | `detector.tptm` beside `--model` | Neural detector model, or `classical` for the classical detector |
| `--charset <chars>` | printable ASCII | Output characters, in class order from 1 |
| `--height <px>` | 32 | Recogniser input height |
| `--max-width <px>` | 512 | Recogniser input width cap |
| `--json` | off | Print a JSON array of `text`, `confidence` and pixel box, in reading order |
| `--version` | | Print the version and exit |
| `-h`, `--help` | | Print usage and exit |

Exit codes: `0` success, `1` runtime error, `2` bad arguments.

## Library

Add the crate with the `std` feature for file loading:

```toml
[dependencies]
tpt-ocr = { path = "../tpt-ocr", features = ["std"] }
```

```rust
use tpt_ocr::native::NativeBackend;
use tpt_ocr::recognize::CrnnRecognizer;
use tpt_ocr::{
    ClassicalDetector, DefaultPostprocessor, DefaultPreprocessor, OcrEngine, OcrImageOwned,
    TensorBackend,
};

const CHARSET: &str = " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut backend = NativeBackend::new();
    backend.load_model(&std::fs::read("models/crnn.tptm")?)?;
    let recognizer = CrnnRecognizer::new(backend, CHARSET, 32, 512)?;

    let engine = OcrEngine::builder()
        .with_preprocessor(DefaultPreprocessor::new())
        .with_detector(ClassicalDetector::default())
        .with_recognizer(recognizer)
        .with_post_processor(DefaultPostprocessor::new())
        .build()?;

    let image = OcrImageOwned::from_file("scan.png")?;
    for line in engine.process(&image.view())?.lines() {
        println!("[{:.2}] {}", line.confidence, line.text);
    }
    Ok(())
}
```

Any stage can be swapped for your own type that implements the matching trait
(`Preprocessor`, `Detector`, `Recognizer`, `PostProcessor`).

Cropping never allocates. `OcrImage::sub_image` returns a view over the parent buffer.

## Features

| Feature | Default | Adds |
|---|---|---|
| `std` | no | File loading, PNG/JPEG I/O (`image` crate), the CLI |
| `serde` | no | `Serialize`/`Deserialize` for output types |

## Building and testing

```sh
cargo test --all-targets --features std,serde                              # full suite
cargo test --all-targets                                                   # no_std core
cargo check --no-default-features --target thumbv7em-none-eabihf           # bare-metal check
```

The examples (data generation, evaluation) need `--features std`. [tools/README.md](tools/README.md) shows how they fit into training.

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
