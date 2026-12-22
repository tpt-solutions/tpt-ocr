// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Downloads a released model and checks it against the release's `SHA256SUMS`.
//!
//! The download uses the system `curl`, which ships with Windows 10 and later, macOS and most
//! Linux systems. That keeps a TLS stack out of the dependency tree (its root certificates are
//! under a licence the project does not allow). The SHA-256 check catches corrupt or truncated
//! downloads. It does not protect against a compromised release, because `SHA256SUMS` is
//! published alongside the model.

use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::Command;

use sha2::{Digest, Sha256};

/// The release that `fetch-model` downloads by default. Update it when a new models release
/// is published.
pub const DEFAULT_RELEASE: &str = "models-2026-12-23";

/// Where releases are downloaded from by default.
pub const DEFAULT_BASE_URL: &str = "https://github.com/tpt-solutions/tpt-ocr/releases/download";

/// The file name for a model name accepted by `fetch-model`.
pub fn model_file(name: &str) -> Option<&'static str> {
    match name {
        "crnn" => Some("crnn.tptm"),
        "crnn_int8" => Some("crnn_int8.tptm"),
        "detector" => Some("detector.tptm"),
        _ => None,
    }
}

/// Parses `SHA256SUMS` text into `(hex digest, file name)` pairs. Accepts the two-space and
/// the `*` (binary) forms, and CRLF line endings. Blank lines are skipped.
pub fn parse_checksums(text: &str) -> Vec<(String, String)> {
    text.lines()
        .map(|line| line.trim_end_matches('\r'))
        .filter(|line| !line.trim().is_empty())
        .filter_map(|line| {
            let (digest, rest) = line.split_once(' ')?;
            let file = rest.strip_prefix(' ').or_else(|| rest.strip_prefix('*'))?;
            Some((digest.to_ascii_lowercase(), file.to_string()))
        })
        .collect()
}

/// The lowercase hex SHA-256 of a file.
pub fn sha256_file(path: &Path) -> io::Result<String> {
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Options for [`fetch_model`].
#[derive(Debug, Clone)]
pub struct FetchOptions {
    /// One of `crnn`, `crnn_int8` or `detector`.
    pub name: String,
    /// Directory the model is written to.
    pub dir: PathBuf,
    /// Release tag, such as `models-2026-12-23`.
    pub release: String,
    /// Base URL. The release files are at `<base_url>/<release>/<file>`. A `file://` URL works
    /// for a local copy.
    pub base_url: String,
}

impl Default for FetchOptions {
    fn default() -> Self {
        Self {
            name: String::new(),
            dir: PathBuf::from("models"),
            release: DEFAULT_RELEASE.to_string(),
            base_url: DEFAULT_BASE_URL.to_string(),
        }
    }
}

/// What [`fetch_model`] did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FetchOutcome {
    /// The file was downloaded and verified.
    Downloaded(PathBuf),
    /// A file with the expected checksum was already in place. Nothing was downloaded.
    UpToDate(PathBuf),
}

fn download(url: &str, dest: &Path) -> Result<(), String> {
    let status = Command::new("curl")
        .args(["--fail", "--silent", "--show-error", "--location", "--output"])
        .arg(dest)
        .arg(url)
        .status()
        .map_err(|e| format!("could not run curl (is it installed and on PATH?): {e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("download failed: {url}"))
    }
}

/// Downloads `options.name` from the release, checks its SHA-256 against `SHA256SUMS`, and
/// writes it to `options.dir`. A file already in place with the right checksum is kept.
pub fn fetch_model(options: &FetchOptions) -> Result<FetchOutcome, String> {
    let file = model_file(&options.name)
        .ok_or_else(|| format!("unknown model '{}': use crnn, crnn_int8 or detector", options.name))?;
    let base = format!("{}/{}", options.base_url.trim_end_matches('/'), options.release);
    fs::create_dir_all(&options.dir).map_err(|e| format!("creating {}: {e}", options.dir.display()))?;

    let sums_path = options.dir.join("SHA256SUMS.download");
    download(&format!("{base}/SHA256SUMS"), &sums_path)?;
    let sums = fs::read_to_string(&sums_path).map_err(|e| format!("reading SHA256SUMS: {e}"));
    let _ = fs::remove_file(&sums_path);
    let sums = sums?;
    let expected = parse_checksums(&sums)
        .into_iter()
        .find(|(_, f)| f == file)
        .map(|(digest, _)| digest)
        .ok_or_else(|| format!("{file} is not listed in SHA256SUMS for release {}", options.release))?;

    let target = options.dir.join(file);
    if target.is_file() && sha256_file(&target).map_err(|e| e.to_string())? == expected {
        return Ok(FetchOutcome::UpToDate(target));
    }

    let partial = options.dir.join(format!("{file}.partial"));
    if let Err(e) = download(&format!("{base}/{file}"), &partial) {
        let _ = fs::remove_file(&partial);
        return Err(e);
    }
    let got = sha256_file(&partial).map_err(|e| e.to_string())?;
    if got != expected {
        let _ = fs::remove_file(&partial);
        return Err(format!("checksum mismatch for {file}: expected {expected}, got {got}"));
    }
    fs::rename(&partial, &target).map_err(|e| format!("writing {}: {e}", target.display()))?;
    Ok(FetchOutcome::Downloaded(target))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_both_checksum_forms_and_crlf() {
        let text = "ABCDEF  crnn.tptm\r\n0123 *detector.tptm\r\n\r\n";
        assert_eq!(
            parse_checksums(text),
            vec![
                ("abcdef".to_string(), "crnn.tptm".to_string()),
                ("0123".to_string(), "detector.tptm".to_string()),
            ]
        );
    }

    #[test]
    fn model_names_map_to_files() {
        assert_eq!(model_file("crnn"), Some("crnn.tptm"));
        assert_eq!(model_file("crnn_int8"), Some("crnn_int8.tptm"));
        assert_eq!(model_file("detector"), Some("detector.tptm"));
        assert_eq!(model_file("everything"), None);
    }

    #[test]
    fn sha256_of_known_content() {
        let dir = std::env::temp_dir().join(format!("tpt-ocr-sha-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("abc.txt");
        fs::write(&path, b"abc").unwrap();
        assert_eq!(
            sha256_file(&path).unwrap(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn unknown_model_is_rejected_before_any_download() {
        let options = FetchOptions { name: "nope".into(), ..FetchOptions::default() };
        assert!(fetch_model(&options).unwrap_err().contains("unknown model"));
    }
}
