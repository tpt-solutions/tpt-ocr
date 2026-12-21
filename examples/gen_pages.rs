// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Writes synthetic text pages for detector training.
//!
//! Usage: cargo run --release --example gen_pages --features std -- <out_dir> <count> <seed>
//!
//! Each page is 320 x 320, binarised with Sauvola (the engine's binarisation step).
//! Output: `<out_dir>/images/<index>.png` and `<out_dir>/labels.tsv`, with one
//! `file<TAB>x,y,w,h;x,y,w,h;...` line per page (ink bounding boxes).

use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

use tpt_ocr::preprocess::{binarize, Sauvola};
use tpt_ocr::synth::{render_page, Rng};

const PAGE: usize = 320;

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 3 {
        return Err("usage: gen_pages <out_dir> <count> <seed>".into());
    }
    let out = PathBuf::from(&args[0]);
    let count: usize = args[1].parse().map_err(|_| "count must be a number")?;
    let seed: u64 = args[2].parse().map_err(|_| "seed must be a number")?;

    let images = out.join("images");
    fs::create_dir_all(&images).map_err(|e| e.to_string())?;

    let mut rng = Rng::new(seed);
    let sauvola = Sauvola::default();
    let mut labels = String::new();
    for i in 0..count {
        let (page, boxes) = render_page(PAGE, PAGE, &mut rng);
        let bin = binarize(&page.view(), &sauvola);
        let name = format!("{i:06}.png");
        bin.save_png(images.join(&name)).map_err(|e| e.to_string())?;
        let cells: Vec<String> = boxes
            .iter()
            .map(|b| format!("{},{},{},{}", b.x, b.y, b.width, b.height))
            .collect();
        // Writing to a String cannot fail.
        let _ = writeln!(labels, "{name}\t{}", cells.join(";"));
    }
    fs::write(out.join("labels.tsv"), labels).map_err(|e| e.to_string())?;
    println!("wrote {count} pages to {}", out.display());
    Ok(())
}
