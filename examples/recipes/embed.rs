// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Recipe: embed tpt-ocr in your own program.
//!
//! Builds an engine from two model files, prints the detected boxes, then the recognised
//! lines. This is the library version of the CLI.
//!
//! Usage: cargo run --release --example embed --features std -- <image> <crnn.tptm> <detector.tptm>

use std::process::ExitCode;

use tpt_ocr::native::NativeBackend;
use tpt_ocr::recognize::CrnnRecognizer;
use tpt_ocr::{DefaultDetector, DefaultPostprocessor, DefaultPreprocessor, OcrEngine, OcrImageOwned, TensorBackend};

/// Must match the charset the recogniser was trained with (printable ASCII).
const CHARSET: &str = " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~";

fn load_backend(path: &str) -> Result<NativeBackend, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("reading {path}: {e}"))?;
    let mut backend = NativeBackend::new();
    backend.load_model(&bytes).map_err(|e| format!("loading {path}: {e}"))?;
    Ok(backend)
}

fn run(image_path: &str, recognizer_path: &str, detector_path: &str) -> Result<(), String> {
    let recognizer = CrnnRecognizer::new(load_backend(recognizer_path)?, CHARSET, 32, 512)
        .map_err(|e| e.to_string())?;
    let engine = OcrEngine::builder()
        .with_preprocessor(DefaultPreprocessor::new())
        .with_detector(DefaultDetector::new(load_backend(detector_path)?))
        .with_recognizer(recognizer)
        .with_post_processor(DefaultPostprocessor::new())
        .build()
        .map_err(|e| e.to_string())?;

    let image = OcrImageOwned::from_file(image_path).map_err(|e| e.to_string())?;

    // Boxes only, without recognition. Pixel coordinates in the source image.
    let regions = engine.detect(&image.view()).map_err(|e| e.to_string())?;
    println!("{} text regions", regions.len());
    for r in &regions {
        println!("box x={} y={} w={} h={}", r.bbox.x, r.bbox.y, r.bbox.width, r.bbox.height);
    }

    // Full pipeline: text in reading order.
    let doc = engine.process(&image.view()).map_err(|e| e.to_string())?;
    for line in doc.lines() {
        println!("[{:.2}] {}", line.confidence, line.text);
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [image, recognizer, detector] = args.as_slice() else {
        eprintln!("usage: embed <image> <crnn.tptm> <detector.tptm>");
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
