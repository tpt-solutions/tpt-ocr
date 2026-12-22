// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! End-to-end regression test: whole pages in, text out, scored by CER.
//!
//! The fixture lives in `tests/fixtures/regression` (made by `examples/gen_regression`),
//! and the two models in `tests/fixtures/models`. Each test runs the full engine on
//! every page and checks the character error rate against a ratchet.
//!
//! Scoring: the reference and hypothesis have all whitespace removed, because the
//! detector does not yet recover spaces. Line order is reading order.
//!
//! The ratchet: the limits below are the current measured values plus a small margin.
//! They only go down. If a change makes CER worse, fix the change. Do not raise a limit
//! to make a change pass.

#![cfg(feature = "std")]

use std::fs;
use std::path::{Path, PathBuf};

use tpt_ocr::native::NativeBackend;
use tpt_ocr::recognize::CrnnRecognizer;
use tpt_ocr::{
    ClassicalDetector, DefaultDetector, DefaultPostprocessor, DefaultPreprocessor, OcrEngine, OcrImageOwned,
    TensorBackend,
};

/// Same charset as `DEFAULT_CHARSET` in `src/main.rs`.
const CHARSET: &str = " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~";

/// Classical detector. Measured 0.0231 on the 40-page fixture with the mixed-data recogniser
/// (0.0254 with the previous fine-tune, 0.0284 before that; 0.6312 on the first 10-page
/// fixture before line merging, the natural-scale recogniser input and the margin).
const MAX_CER_CLASSICAL: f64 = 0.025;
/// Neural detector, the CLI default. Measured 0.0192 on the 40-page fixture with the
/// mixed-data recogniser (0.0161 with the previous fine-tune, 0.0223 before that; 0.3085 on
/// the 10-page fixture before the same changes).
const MAX_CER_NEURAL: f64 = 0.020;
/// CER with spaces kept, so missing word breaks count. Measured with the space bias in
/// `recognize::SPACE_BIAS` (2.0): neural 0.0233, classical 0.0329. Without the bias the
/// neural value was 0.0288.
const MAX_CER_SPACED_NEURAL: f64 = 0.025;
const MAX_CER_SPACED_CLASSICAL: f64 = 0.035;

fn fixture(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(path)
}

fn recognizer() -> CrnnRecognizer<NativeBackend> {
    let mut backend = NativeBackend::new();
    backend
        .load_model(&fs::read(fixture("models/crnn_int8.tptm")).expect("read recogniser model"))
        .expect("load recogniser model");
    CrnnRecognizer::new(backend, CHARSET, 32, 512).expect("build recogniser")
}

fn engine(neural_detector: bool) -> OcrEngine {
    let builder = OcrEngine::builder()
        .with_preprocessor(DefaultPreprocessor::new())
        .with_recognizer(recognizer())
        .with_post_processor(DefaultPostprocessor::new());
    if neural_detector {
        let mut backend = NativeBackend::new();
        backend
            .load_model(&fs::read(fixture("models/detector.tptm")).expect("read detector model"))
            .expect("load detector model");
        builder.with_detector(DefaultDetector::new(backend)).build().expect("build engine")
    } else {
        builder.with_detector(ClassicalDetector::default()).build().expect("build engine")
    }
}

fn edit_distance(a: &[char], b: &[char]) -> usize {
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.iter().enumerate() {
        let mut cur = vec![i + 1];
        for (j, cb) in b.iter().enumerate() {
            let sub = prev[j] + usize::from(ca != cb);
            cur.push(sub.min(prev[j + 1] + 1).min(cur[j] + 1));
        }
        prev = cur;
    }
    prev[b.len()]
}

fn strip_ws(s: &str) -> Vec<char> {
    s.chars().filter(|c| !c.is_whitespace()).collect()
}

/// Runs the engine on every fixture page. Returns the overall CER with whitespace removed,
/// and the CER with spaces kept (so a missing space between words counts as an error).
fn corpus_cer(neural_detector: bool) -> (f64, f64) {
    let engine = engine(neural_detector);
    let labels = fs::read_to_string(fixture("regression/labels.tsv")).expect("read labels");
    let (mut edits, mut ref_chars, mut pages) = (0usize, 0usize, 0usize);
    let (mut spaced_edits, mut spaced_chars) = (0usize, 0usize);
    for row in labels.lines() {
        let mut cols = row.split('\t');
        let name = cols.next().expect("page name");
        let truth: String = cols.collect::<Vec<_>>().concat();
        let image = OcrImageOwned::from_file(fixture("regression/images").join(name)).expect("read page");
        let doc = engine.process(&image.view()).expect("run engine");
        let hyp: String = doc.lines().map(|l| l.text.as_str()).collect();

        let (t, h) = (strip_ws(&truth), strip_ws(&hyp));
        let e = edit_distance(&h, &t);
        eprintln!("{name}: edits {e} / {} chars  hyp {hyp:?}", t.len());
        edits += e;
        ref_chars += t.len();
        spaced_edits += edit_distance(&hyp.chars().collect::<Vec<_>>(), &truth.chars().collect::<Vec<_>>());
        spaced_chars += truth.chars().count();
        pages += 1;
    }
    assert!(pages > 0, "fixture has no pages");
    let cer = edits as f64 / ref_chars.max(1) as f64;
    let spaced = spaced_edits as f64 / spaced_chars.max(1) as f64;
    eprintln!("neural detector: {neural_detector}  pages {pages}  CER {cer:.4}  CER with spaces {spaced:.4}");
    (cer, spaced)
}

#[test]
fn classical_detector_cer_within_ratchet() {
    let (cer, spaced) = corpus_cer(false);
    assert!(
        cer <= MAX_CER_CLASSICAL,
        "classical-detector CER {cer:.4} is above the ratchet {MAX_CER_CLASSICAL:.4}"
    );
    assert!(
        spaced <= MAX_CER_SPACED_CLASSICAL,
        "classical-detector CER with spaces {spaced:.4} is above the ratchet {MAX_CER_SPACED_CLASSICAL:.4}"
    );
}

#[test]
fn neural_detector_cer_within_ratchet() {
    let (cer, spaced) = corpus_cer(true);
    assert!(
        cer <= MAX_CER_NEURAL,
        "neural-detector CER {cer:.4} is above the ratchet {MAX_CER_NEURAL:.4}"
    );
    assert!(
        spaced <= MAX_CER_SPACED_NEURAL,
        "neural-detector CER with spaces {spaced:.4} is above the ratchet {MAX_CER_SPACED_NEURAL:.4}"
    );
}
