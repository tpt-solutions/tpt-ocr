// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! End-to-end test of the `tpt-ocr` binary with a hand-built model.

#![cfg(feature = "std")]

use std::path::PathBuf;
use std::process::Command;

use tpt_ocr::native::{encode_model, Layer};

/// A model that maps every column to logits favouring `favoured` (a class index).
fn constant_model(classes: usize, favoured: usize) -> Vec<u8> {
    let mut bias = vec![0.0f32; classes];
    bias[favoured] = 10.0;
    encode_model(&[
        Layer::MeanOverHeight,
        Layer::ToSequence,
        Layer::Linear { in_f: 1, out_f: classes, weight: vec![0.0; classes], bias },
    ])
}

/// Writes a 200x60 page with one dark block, saved as a PNG.
fn write_page(dir: &std::path::Path) -> PathBuf {
    let path = dir.join("page.png");
    let (w, h) = (200u32, 60u32);
    let mut img = image::GrayImage::from_pixel(w, h, image::Luma([255u8]));
    for y in 20..32 {
        for x in 20..120 {
            img.put_pixel(x, y, image::Luma([0u8]));
        }
    }
    img.save(&path).unwrap();
    path
}

fn scratch_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("tpt-ocr-cli-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn recognises_text_with_model() {
    let dir = scratch_dir("ok");
    let page = write_page(&dir);
    let model = dir.join("model.tptm");
    // Charset "ab" gives classes 0 (blank), 1 = 'a', 2 = 'b'. Favour 'a' everywhere.
    std::fs::write(&model, constant_model(3, 1)).unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_tpt-ocr"))
        .arg(&page)
        .arg("--model")
        .arg(&model)
        .arg("--charset")
        .arg("ab")
        .output()
        .unwrap();
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.starts_with('['), "unexpected output: {stdout}");
    assert!(stdout.contains("] a"), "unexpected output: {stdout}");
}

#[test]
fn blank_model_prints_nothing() {
    let dir = scratch_dir("blank");
    let page = write_page(&dir);
    let model = dir.join("model.tptm");
    std::fs::write(&model, constant_model(3, 0)).unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_tpt-ocr"))
        .arg(&page)
        .arg("--model")
        .arg(&model)
        .arg("--charset")
        .arg("ab")
        .output()
        .unwrap();
    assert!(out.status.success());
    assert!(out.stdout.is_empty());
}

#[test]
fn missing_model_is_a_usage_error() {
    let dir = scratch_dir("usage");
    let page = write_page(&dir);
    let out = Command::new(env!("CARGO_BIN_EXE_tpt-ocr")).arg(&page).output().unwrap();
    assert_eq!(out.status.code(), Some(2));
}
