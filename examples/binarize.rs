// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Loads an image, runs grayscale + Sauvola + deskew, and saves the result.
//!
//! Usage: cargo run --example binarize --features std -- <input> <output.png>

use tpt_ocr::{DefaultPreprocessor, OcrError, OcrImageOwned, Preprocessor};

fn main() -> Result<(), OcrError> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: binarize <input> <output.png>");
        std::process::exit(2);
    }
    let input = OcrImageOwned::from_file(&args[1])?;
    let out = DefaultPreprocessor::new().process(&input.view())?.binary;
    out.save_png(&args[2])?;
    println!("wrote {} ({}x{})", args[2], out.width(), out.height());
    Ok(())
}
