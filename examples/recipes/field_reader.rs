// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Recipe: a fixed-format field reader.
//!
//! Keeps only the lines that match a known format, here a serial number such as `AB-1234`
//! (two capital letters, a dash, four digits). Spaces are removed and letters are upper-cased
//! before the check. Other lines are dropped and listed on stderr, so you can see what was
//! rejected. Change `matches_serial` for your own format.
//!
//! Usage: cargo run --release --example field_reader --features std -- <image> <crnn.tptm> <detector.tptm>

use std::process::ExitCode;

use tpt_ocr::native::NativeBackend;
use tpt_ocr::recognize::CrnnRecognizer;
use tpt_ocr::{
    DefaultDetector, DefaultPreprocessor, Document, Line, OcrEngine, OcrError, OcrImageOwned, PostProcessor,
    TensorBackend,
};

const CHARSET: &str = " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~";

/// True for `AB-1234`: two capitals, a dash, four digits.
fn matches_serial(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 7
        && b[0].is_ascii_uppercase()
        && b[1].is_ascii_uppercase()
        && b[2] == b'-'
        && b[3..].iter().all(u8::is_ascii_digit)
}

/// Keeps only lines in the field format. Keeps reading order.
struct FieldFormat;

impl PostProcessor for FieldFormat {
    fn process(&self, lines: Vec<Line>) -> Result<Document, OcrError> {
        let mut kept = Vec::new();
        for mut line in lines {
            let cleaned: String = line.text.chars().filter(|c| !c.is_whitespace()).collect();
            let cleaned = cleaned.to_ascii_uppercase();
            if matches_serial(&cleaned) {
                line.text = cleaned;
                kept.push(line);
            } else {
                eprintln!("rejected: {:?} (confidence {:.2})", line.text, line.confidence);
            }
        }
        Ok(Document::new(kept))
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
        .with_recognizer(crnn)
        .with_post_processor(FieldFormat)
        .build()
        .map_err(|e| e.to_string())?;
    let image = OcrImageOwned::from_file(image_path).map_err(|e| e.to_string())?;
    let doc = engine.process(&image.view()).map_err(|e| e.to_string())?;
    for line in doc.lines() {
        println!("{} at x={} y={}", line.text, line.bbox.x, line.bbox.y);
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [image, recognizer, detector] = args.as_slice() else {
        eprintln!("usage: field_reader <image> <crnn.tptm> <detector.tptm>");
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
