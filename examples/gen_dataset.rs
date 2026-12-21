// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Writes synthetic text-line images and a label file.
//!
//! Usage: cargo run --release --example gen_dataset --features std -- <out_dir> <count> <seed>
//!
//! Output: `<out_dir>/images/<index>.png` and `<out_dir>/labels.tsv`
//! (one `file<TAB>text` line per image).

use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

use tpt_ocr::synth::{render_line, sample_text, Rng};

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 3 {
        return Err("usage: gen_dataset <out_dir> <count> <seed>".into());
    }
    let out = PathBuf::from(&args[0]);
    let count: usize = args[1].parse().map_err(|_| "count must be a number")?;
    let seed: u64 = args[2].parse().map_err(|_| "seed must be a number")?;

    let images = out.join("images");
    fs::create_dir_all(&images).map_err(|e| e.to_string())?;

    let mut rng = Rng::new(seed);
    let mut labels = String::new();
    let mut written = 0usize;
    while written < count {
        let text = sample_text(&mut rng);
        let Some(img) = render_line(&text, &mut rng) else { continue };
        let name = format!("{written:06}.png");
        img.save_png(images.join(&name)).map_err(|e| e.to_string())?;
        // Writing to a String cannot fail.
        let _ = writeln!(labels, "{name}\t{text}");
        written += 1;
    }
    fs::write(out.join("labels.tsv"), labels).map_err(|e| e.to_string())?;
    println!("wrote {written} lines to {}", out.display());
    Ok(())
}
