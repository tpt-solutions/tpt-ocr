// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Evaluates a detector on labelled pages: box precision, recall and F1.
//!
//! Usage: cargo run --release --example eval_detect --features std -- <dataset_dir> <model.tptm> [limit]
//!
//! With `<model>` set to `classical`, the classical detector is used instead.
//! A predicted box matches a ground-truth box when their IoU is at least 0.5.
//! Matching is greedy, by descending IoU.

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use tpt_ocr::native::NativeBackend;
use tpt_ocr::{ClassicalDetector, DefaultDetector, Detector, OcrImageOwned, Rect, TensorBackend};

fn iou(a: &Rect, b: &Rect) -> f64 {
    let x0 = a.x.max(b.x);
    let y0 = a.y.max(b.y);
    let x1 = a.right().min(b.right());
    let y1 = a.bottom().min(b.bottom());
    if x1 <= x0 || y1 <= y0 {
        return 0.0;
    }
    let inter = ((x1 - x0) * (y1 - y0)) as f64;
    let union = (a.width * a.height + b.width * b.height) as f64 - inter;
    inter / union
}

fn parse_boxes(s: &str) -> Vec<Rect> {
    s.split(';')
        .filter(|t| !t.is_empty())
        .filter_map(|t| {
            let v: Vec<usize> = t.split(',').filter_map(|n| n.parse().ok()).collect();
            (v.len() == 4).then(|| Rect::new(v[0], v[1], v[2], v[3]))
        })
        .collect()
}

fn run<D: Detector>(det: &D, dir: &std::path::Path, labels: &str, limit: usize) -> Result<(), String> {
    let (mut tp, mut fp, mut fn_) = (0usize, 0usize, 0usize);
    let mut pages = 0usize;
    let mut elapsed = 0f64;
    for line in labels.lines().take(limit) {
        let Some((name, boxes)) = line.split_once('\t') else { continue };
        let gt = parse_boxes(boxes);
        let img = OcrImageOwned::from_file(dir.join("images").join(name)).map_err(|e| e.to_string())?;
        let t0 = Instant::now();
        let pred: Vec<Rect> = det
            .detect(&img.view())
            .map_err(|e| e.to_string())?
            .into_iter()
            .map(|r| r.bbox)
            .collect();
        elapsed += t0.elapsed().as_secs_f64();

        // Greedy one-to-one matching by IoU.
        let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
        for (i, p) in pred.iter().enumerate() {
            for (j, g) in gt.iter().enumerate() {
                let v = iou(p, g);
                if v >= 0.5 {
                    pairs.push((v, i, j));
                }
            }
        }
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
        let (mut used_p, mut used_g) = (vec![false; pred.len()], vec![false; gt.len()]);
        let mut matched = 0;
        for (_, i, j) in pairs {
            if !used_p[i] && !used_g[j] {
                used_p[i] = true;
                used_g[j] = true;
                matched += 1;
            }
        }
        tp += matched;
        fp += pred.len() - matched;
        fn_ += gt.len() - matched;
        pages += 1;
    }
    let precision = tp as f64 / (tp + fp).max(1) as f64;
    let recall = tp as f64 / (tp + fn_).max(1) as f64;
    let f1 = 2.0 * precision * recall / (precision + recall).max(1e-9);
    println!(
        "pages {pages}  boxes: P {precision:.4} R {recall:.4} F1 {f1:.4}  ({:.1} ms/page)",
        1000.0 * elapsed / pages.max(1) as f64
    );
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        return Err("usage: eval_detect <dataset_dir> <model.tptm|classical> [limit]".into());
    }
    let dir = PathBuf::from(&args[0]);
    let limit: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(usize::MAX);
    let labels = fs::read_to_string(dir.join("labels.tsv")).map_err(|e| e.to_string())?;

    if args[1] == "classical" {
        run(&ClassicalDetector::default(), &dir, &labels, limit)
    } else {
        let model = fs::read(&args[1]).map_err(|e| e.to_string())?;
        let mut backend = NativeBackend::new();
        backend.load_model(&model).map_err(|e| e.to_string())?;
        run(&DefaultDetector::new(backend), &dir, &labels, limit)
    }
}
