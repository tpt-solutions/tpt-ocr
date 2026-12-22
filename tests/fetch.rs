// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `fetch-model` against a local release folder, through a `file://` base URL. This runs the
//! real `curl` download and the checksum path, without a network.

#![cfg(feature = "std")]

use std::fs;
use std::path::{Path, PathBuf};

use tpt_ocr::fetch::{fetch_model, sha256_file, FetchOptions, FetchOutcome};

const TAG: &str = "models-test";

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("tpt-ocr-fetch-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Builds `<root>/<TAG>/` with fake model files and a matching `SHA256SUMS`, and returns the
/// `file://` base URL for `<root>`.
fn make_release(root: &Path) -> String {
    let release = root.join(TAG);
    fs::create_dir_all(&release).unwrap();
    let mut sums = String::new();
    for file in ["crnn.tptm", "crnn_int8.tptm", "detector.tptm"] {
        fs::write(release.join(file), format!("fake {file}")).unwrap();
        sums.push_str(&format!("{}  {file}\n", sha256_file(&release.join(file)).unwrap()));
    }
    fs::write(release.join("SHA256SUMS"), sums).unwrap();
    let p = root.to_string_lossy().replace('\\', "/");
    format!("file:///{}", p.trim_start_matches('/'))
}

fn options(name: &str, dir: &Path, base_url: &str) -> FetchOptions {
    FetchOptions {
        name: name.into(),
        dir: dir.to_path_buf(),
        release: TAG.into(),
        base_url: base_url.into(),
    }
}

#[test]
fn downloads_verifies_and_then_reports_up_to_date() {
    let root = scratch("ok");
    let base = make_release(&root.join("base"));
    let dest = root.join("dest");

    let first = fetch_model(&options("crnn", &dest, &base)).unwrap();
    assert_eq!(first, FetchOutcome::Downloaded(dest.join("crnn.tptm")));
    assert_eq!(fs::read_to_string(dest.join("crnn.tptm")).unwrap(), "fake crnn.tptm");
    assert!(!dest.join("SHA256SUMS.download").exists());

    let second = fetch_model(&options("crnn", &dest, &base)).unwrap();
    assert_eq!(second, FetchOutcome::UpToDate(dest.join("crnn.tptm")));
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn checksum_mismatch_is_an_error_and_leaves_no_file() {
    let root = scratch("bad");
    let base = make_release(&root.join("base"));
    // Corrupt the file after SHA256SUMS was written.
    fs::write(root.join("base").join(TAG).join("detector.tptm"), "corrupted").unwrap();
    let dest = root.join("dest");

    let err = fetch_model(&options("detector", &dest, &base)).unwrap_err();
    assert!(err.contains("checksum mismatch"), "{err}");
    assert!(!dest.join("detector.tptm").exists());
    assert!(!dest.join("detector.tptm.partial").exists());
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn missing_release_is_an_error() {
    let root = scratch("missing");
    let base = make_release(&root.join("base"));
    let mut opts = options("crnn", &root.join("dest"), &base);
    opts.release = "no-such-release".into();
    assert!(fetch_model(&opts).is_err());
    let _ = fs::remove_dir_all(&root);
}
