// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Writes the end-to-end regression fixture: small grey pages with known text.
//!
//! Usage: cargo run --release --example gen_regression --features std -- <out_dir> <pages> <seed>
//!
//! Output: `<out_dir>/images/<index>.png` (grey pages, 480 x 320) and
//! `<out_dir>/labels.tsv`, with one `file<TAB>line 1<TAB>line 2...` row per page.
//! Lines are listed top to bottom. Text never contains a tab.

use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

use tpt_ocr::synth::{render_line, sample_text, Rng};
use tpt_ocr::OcrImageOwned;

const W: usize = 480;
const H: usize = 320;
const LINE_H: usize = 32;
const MARGIN: usize = 16;

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 3 {
        return Err("usage: gen_regression <out_dir> <pages> <seed>".into());
    }
    let out = PathBuf::from(&args[0]);
    let pages: usize = args[1].parse().map_err(|_| "pages must be a number")?;
    let seed: u64 = args[2].parse().map_err(|_| "seed must be a number")?;

    let images = out.join("images");
    fs::create_dir_all(&images).map_err(|e| e.to_string())?;

    let mut rng = Rng::new(seed);
    let mut labels = String::new();
    for i in 0..pages {
        let mut canvas = vec![255u8; W * H];
        let n_lines = 3 + rng.below(3);
        let mut texts = Vec::new();
        let mut y = MARGIN;
        for _ in 0..n_lines {
            // Draw until the line fits the page width.
            let (text, img) = loop {
                let text = sample_text(&mut rng);
                if let Some(img) = render_line(&text, &mut rng) {
                    if img.width() + 2 * MARGIN <= W {
                        break (text, img);
                    }
                }
            };
            let x = MARGIN + rng.below(W - 2 * MARGIN - img.width() + 1);
            let src = img.as_bytes();
            for r in 0..LINE_H {
                for c in 0..img.width() {
                    canvas[(y + r) * W + x + c] = src[r * img.width() + c];
                }
            }
            texts.push(text);
            y += LINE_H + MARGIN + rng.below(MARGIN);
        }
        assert!(y <= H, "page overflow");

        let name = format!("{i:03}.png");
        let page = OcrImageOwned::new(canvas, W, H, 1).map_err(|e| e.to_string())?;
        page.save_png(images.join(&name)).map_err(|e| e.to_string())?;
        // Writing to a String cannot fail.
        let _ = write!(labels, "{name}");
        for t in &texts {
            let _ = write!(labels, "\t{t}");
        }
        labels.push('\n');
    }
    fs::write(out.join("labels.tsv"), labels).map_err(|e| e.to_string())?;
    println!("wrote {pages} pages to {}", out.display());
    Ok(())
}
