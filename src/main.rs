// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `tpt-ocr` command-line tool: recognises the text in an image.
//!
//! ```text
//! tpt-ocr <image> --model <model.tptm> [--charset <chars>] [--height <px>] [--max-width <px>]
//! ```
//!
//! Each detected line is printed as `[confidence] text`.

use std::process::ExitCode;

use tpt_ocr::native::NativeBackend;
use tpt_ocr::recognize::CrnnRecognizer;
use tpt_ocr::{
    ClassicalDetector, DefaultDetector, DefaultPostprocessor, DefaultPreprocessor, OcrEngine, OcrImageOwned,
    TensorBackend,
};

/// Printable ASCII, 0x20 to 0x7E in code order. Class k maps to the k-th character (1-based).
const DEFAULT_CHARSET: &str = " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~";

struct Options {
    image: String,
    model: String,
    charset: String,
    height: usize,
    max_width: usize,
    detector: Option<String>,
}

fn usage() -> &'static str {
    "usage: tpt-ocr <image> --model <model.tptm> [--detector <model.tptm>] [--charset <chars>] [--height <px>] [--max-width <px>]"
}

fn parse_args(args: &[String]) -> Result<Options, String> {
    let mut image = None;
    let mut model = None;
    let mut charset = DEFAULT_CHARSET.to_string();
    let mut height = 32usize;
    let mut max_width = 512usize;
    let mut detector = None;

    let mut it = args.iter();
    while let Some(arg) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or(format!("{name} needs a value"));
        match arg.as_str() {
            "--model" => model = Some(value("--model")?),
            "--charset" => charset = value("--charset")?,
            "--detector" => detector = Some(value("--detector")?),
            "--height" => height = value("--height")?.parse().map_err(|_| "--height must be a number")?,
            "--max-width" => {
                max_width = value("--max-width")?.parse().map_err(|_| "--max-width must be a number")?
            }
            s if s.starts_with("--") => return Err(format!("unknown option {s}")),
            s => {
                if image.replace(s.to_string()).is_some() {
                    return Err("only one image may be given".into());
                }
            }
        }
    }
    Ok(Options {
        image: image.ok_or("no image given")?,
        model: model.ok_or("--model is required")?,
        charset,
        height,
        max_width,
        detector,
    })
}

fn run(opts: &Options) -> Result<(), String> {
    let image = OcrImageOwned::from_file(&opts.image).map_err(|e| e.to_string())?;
    let bytes = std::fs::read(&opts.model).map_err(|e| format!("reading model: {e}"))?;

    let mut backend = NativeBackend::new();
    tpt_ocr::TensorBackend::load_model(&mut backend, &bytes).map_err(|e| e.to_string())?;
    let recognizer = CrnnRecognizer::new(backend, &opts.charset, opts.height, opts.max_width)
        .map_err(|e| e.to_string())?;

    let builder = OcrEngine::builder()
        .with_preprocessor(DefaultPreprocessor::new())
        .with_recognizer(recognizer)
        .with_post_processor(DefaultPostprocessor::new());
    let engine = match &opts.detector {
        None => builder.with_detector(ClassicalDetector::default()).build(),
        Some(path) => {
            let bytes = std::fs::read(path).map_err(|e| format!("reading detector: {e}"))?;
            let mut backend = NativeBackend::new();
            backend.load_model(&bytes).map_err(|e| e.to_string())?;
            builder.with_detector(DefaultDetector::new(backend)).build()
        }
    }
    .map_err(|e| e.to_string())?;

    let doc = engine.process(&image.view()).map_err(|e| e.to_string())?;
    for line in doc.lines() {
        println!("[{:.2}] {}", line.confidence, line.text);
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{}", usage());
        return ExitCode::SUCCESS;
    }
    let opts = match parse_args(&args) {
        Ok(o) => o,
        Err(msg) => {
            eprintln!("error: {msg}");
            eprintln!("{}", usage());
            return ExitCode::from(2);
        }
    };
    match run(&opts) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
