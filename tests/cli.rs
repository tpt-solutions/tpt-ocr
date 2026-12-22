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
        .arg("--detector")
        .arg("classical")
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
        .arg("--detector")
        .arg("classical")
        .output()
        .unwrap();
    assert!(out.status.success());
    assert!(out.stdout.is_empty());
}

#[test]
fn neural_detector_is_default_and_its_absence_is_reported() {
    let dir = scratch_dir("nodet");
    let page = write_page(&dir);
    let model = dir.join("model.tptm");
    std::fs::write(&model, constant_model(3, 1)).unwrap();

    // No --detector and no detector.tptm beside the model: a runtime error, not a silent fallback.
    let out = Command::new(env!("CARGO_BIN_EXE_tpt-ocr"))
        .arg(&page)
        .arg("--model")
        .arg(&model)
        .arg("--charset")
        .arg("ab")
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("detector.tptm"), "stderr: {stderr}");
}

#[test]
fn json_output_has_text_confidence_and_box() {
    let dir = scratch_dir("json");
    let page = write_page(&dir);
    let model = dir.join("model.tptm");
    std::fs::write(&model, constant_model(3, 1)).unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_tpt-ocr"))
        .arg(&page)
        .arg("--model")
        .arg(&model)
        .arg("--charset")
        .arg("ab")
        .arg("--detector")
        .arg("classical")
        .arg("--json")
        .output()
        .unwrap();
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.starts_with("[\n"), "unexpected output: {stdout}");
    assert!(stdout.contains("\"text\": \"a\""), "unexpected output: {stdout}");
    assert!(stdout.contains("\"confidence\": "), "unexpected output: {stdout}");
    assert!(stdout.contains("\"width\": "), "unexpected output: {stdout}");
}

#[test]
fn version_flag_prints_package_version() {
    let out = Command::new(env!("CARGO_BIN_EXE_tpt-ocr")).arg("--version").output().unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(stdout.trim(), format!("tpt-ocr {}", env!("CARGO_PKG_VERSION")));
}

#[test]
fn directory_and_stdin_inputs() {
    use std::io::Write;
    use std::process::Stdio;

    let dir = scratch_dir("multi");
    let page = write_page(&dir);
    let images = dir.join("images");
    std::fs::create_dir_all(&images).unwrap();
    std::fs::copy(&page, images.join("a.png")).unwrap();
    std::fs::copy(&page, images.join("b.png")).unwrap();
    std::fs::write(images.join("notes.txt"), "not an image").unwrap();
    let model = dir.join("model.tptm");
    std::fs::write(&model, constant_model(3, 1)).unwrap();

    // Directory: every PNG in it, sorted, one tab-prefixed line per detected line.
    let out = Command::new(env!("CARGO_BIN_EXE_tpt-ocr"))
        .arg(&images)
        .arg("--model")
        .arg(&model)
        .arg("--charset")
        .arg("ab")
        .arg("--detector")
        .arg("classical")
        .output()
        .unwrap();
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("a.png\t["), "unexpected output: {stdout}");
    assert!(stdout.contains("b.png\t["), "unexpected output: {stdout}");
    assert!(!stdout.contains("notes"), "non-image file was read: {stdout}");

    // Stdin: `-` reads the image bytes from standard input.
    let mut child = Command::new(env!("CARGO_BIN_EXE_tpt-ocr"))
        .arg("-")
        .arg("--model")
        .arg(&model)
        .arg("--charset")
        .arg("ab")
        .arg("--detector")
        .arg("classical")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(&std::fs::read(&page).unwrap()).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    // One input: no name prefix, same format as a single file.
    assert!(stdout.starts_with('[') && stdout.contains("] a"), "unexpected output: {stdout}");
}

#[test]
fn missing_model_is_a_usage_error() {
    let dir = scratch_dir("usage");
    let page = write_page(&dir);
    let out = Command::new(env!("CARGO_BIN_EXE_tpt-ocr")).arg(&page).output().unwrap();
    assert_eq!(out.status.code(), Some(2));
}
