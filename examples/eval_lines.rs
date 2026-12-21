// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Evaluates a TPTM model on labelled line images, using NativeBackend.
//!
//! Usage: cargo run --release --example eval_lines --features std -- <dataset_dir> <model.tptm> [limit]
//!
//! Each image is recognised as a single region, with no detection step. Prints
//! character error rate (CER) and exact-match rate.

use std::fs;
use std::path::PathBuf;

use tpt_ocr::native::NativeBackend;
use tpt_ocr::recognize::CrnnRecognizer;
use tpt_ocr::{OcrImageOwned, Recognizer, Rect, TensorBackend, TextRegion};

const CHARSET: &str = " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~";

fn edit_distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut cur = vec![i + 1];
        for (j, &cb) in b.iter().enumerate() {
            let sub = prev[j] + usize::from(ca != cb);
            cur.push(sub.min(prev[j + 1] + 1).min(cur[j] + 1));
        }
        prev = cur;
    }
    prev[b.len()]
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        return Err("usage: eval_lines <dataset_dir> <model.tptm> [limit]".into());
    }
    let dir = PathBuf::from(&args[0]);
    let limit: usize = args.get(2).map(|s| s.parse().unwrap_or(usize::MAX)).unwrap_or(usize::MAX);

    let model = fs::read(&args[1]).map_err(|e| e.to_string())?;
    let mut backend = NativeBackend::new();
    backend.load_model(&model).map_err(|e| e.to_string())?;
    let rec = CrnnRecognizer::new(backend, CHARSET, 32, 1024).map_err(|e| e.to_string())?;

    let labels = fs::read_to_string(dir.join("labels.tsv")).map_err(|e| e.to_string())?;
    let (mut errors, mut chars, mut exact, mut n) = (0usize, 0usize, 0usize, 0usize);
    let mut recognise_secs = 0f64;
    for line in labels.lines().take(limit) {
        let Some((name, text)) = line.split_once('\t') else { continue };
        let img = OcrImageOwned::from_file(dir.join("images").join(name)).map_err(|e| e.to_string())?;
        let region = TextRegion {
            polygon: Vec::new(),
            bbox: Rect::new(0, 0, img.width(), img.height()),
        };
        let t0 = std::time::Instant::now();
        let hyp = rec
            .recognize(&img.view(), &[region])
            .map_err(|e| e.to_string())?
            .first()
            .map(|l| l.text.clone())
            .unwrap_or_default();
        recognise_secs += t0.elapsed().as_secs_f64();
        errors += edit_distance(&hyp, text);
        chars += text.chars().count();
        exact += usize::from(hyp == text);
        n += 1;
    }
    let model_bytes = fs::metadata(&args[1]).map(|m| m.len()).unwrap_or(0);
    println!(
        "lines {n}  CER {:.4}  exact {:.4}  {:.2} ms/line  model {} bytes",
        errors as f64 / chars.max(1) as f64,
        exact as f64 / n.max(1) as f64,
        1000.0 * recognise_secs / n.max(1) as f64,
        model_bytes
    );
    Ok(())
}
