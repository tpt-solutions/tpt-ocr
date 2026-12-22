//! Reads text from an image with tpt-ocr.
//!
//! Usage: cargo run --release -- <image> <crnn.tptm> <detector.tptm>

use std::process::ExitCode;

use tpt_ocr::native::NativeBackend;
use tpt_ocr::recognize::CrnnRecognizer;
use tpt_ocr::{DefaultDetector, DefaultPostprocessor, DefaultPreprocessor, OcrEngine, OcrImageOwned, TensorBackend};

/// Printable ASCII. Must match the charset the recogniser was trained with.
const CHARSET: &str = " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~";

fn load_backend(path: &str) -> Result<NativeBackend, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("reading {path}: {e}"))?;
    let mut backend = NativeBackend::new();
    backend.load_model(&bytes).map_err(|e| format!("loading {path}: {e}"))?;
    Ok(backend)
}

fn run(image: &str, recognizer: &str, detector: &str) -> Result<(), String> {
    let recognizer = CrnnRecognizer::new(load_backend(recognizer)?, CHARSET, 32, 512).map_err(|e| e.to_string())?;
    let engine = OcrEngine::builder()
        .with_preprocessor(DefaultPreprocessor::new())
        .with_detector(DefaultDetector::new(load_backend(detector)?))
        .with_recognizer(recognizer)
        .with_post_processor(DefaultPostprocessor::new())
        .build()
        .map_err(|e| e.to_string())?;
    let image = OcrImageOwned::from_file(image).map_err(|e| e.to_string())?;
    let doc = engine.process(&image.view()).map_err(|e| e.to_string())?;
    for line in doc.lines() {
        println!("[{:.2}] {}", line.confidence, line.text);
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [image, recognizer, detector] = args.as_slice() else {
        eprintln!("usage: {{project-name}} <image> <crnn.tptm> <detector.tptm>");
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
