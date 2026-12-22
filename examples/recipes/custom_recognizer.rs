// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Recipe: a custom recogniser that wraps the bundled one.
//!
//! `DigitsOnly` runs the CRNN as usual, then keeps only the digits in each line. It is
//! useful for meter readings and serial numbers, where a letter is always a misread.
//! Any type that implements `Recognizer` can be plugged into the engine the same way.
//!
//! Usage: cargo run --release --example custom_recognizer --features std -- <image> <crnn.tptm> <detector.tptm>

use std::process::ExitCode;

use tpt_ocr::native::NativeBackend;
use tpt_ocr::recognize::CrnnRecognizer;
use tpt_ocr::{
    DefaultDetector, DefaultPostprocessor, DefaultPreprocessor, Line, OcrEngine, OcrError, OcrImage, OcrImageOwned,
    Recognizer, TensorBackend, TextRegion,
};

const CHARSET: &str = " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~";

/// Wraps another recogniser and keeps only ASCII digits in each line.
struct DigitsOnly<R: Recognizer> {
    inner: R,
}

impl<R: Recognizer> Recognizer for DigitsOnly<R> {
    fn recognize(&self, image: &OcrImage, regions: &[TextRegion]) -> Result<Vec<Line>, OcrError> {
        let lines = self.inner.recognize(image, regions)?;
        Ok(lines
            .into_iter()
            .filter_map(|mut line| {
                line.text.retain(|c| c.is_ascii_digit());
                (!line.text.is_empty()).then_some(line)
            })
            .collect())
    }
}

fn load_backend(path: &str) -> Result<NativeBackend, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("reading {path}: {e}"))?;
    let mut backend = NativeBackend::new();
    backend.load_model(&bytes).map_err(|e| format!("loading {path}: {e}"))?;
    Ok(backend)
}

fn run(image_path: &str, recognizer_path: &str, detector_path: &str) -> Result<(), String> {
    let crnn = CrnnRecognizer::new(load_backend(recognizer_path)?, CHARSET, 32, 512).map_err(|e| e.to_string())?;
    let engine = OcrEngine::builder()
        .with_preprocessor(DefaultPreprocessor::new())
        .with_detector(DefaultDetector::new(load_backend(detector_path)?))
        .with_recognizer(DigitsOnly { inner: crnn })
        .with_post_processor(DefaultPostprocessor::new())
        .build()
        .map_err(|e| e.to_string())?;
    let image = OcrImageOwned::from_file(image_path).map_err(|e| e.to_string())?;
    let doc = engine.process(&image.view()).map_err(|e| e.to_string())?;
    for line in doc.lines() {
        println!("[{:.2}] {}", line.confidence, line.text);
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [image, recognizer, detector] = args.as_slice() else {
        eprintln!("usage: custom_recognizer <image> <crnn.tptm> <detector.tptm>");
        return ExitCode::from(2);
    };
    match run(image, recognizer, detector) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
