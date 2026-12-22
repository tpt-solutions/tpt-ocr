// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `tpt-ocr` command-line tool: recognises the text in an image.
//!
//! ```text
//! tpt-ocr <image|dir|-> ... --model <model.tptm> [--detector <model.tptm|classical>] [--charset <chars>] [--height <px>] [--max-width <px>] [--threshold <0..1>] [--json]
//! ```
//!
//! Inputs: a PNG or JPEG file, a directory (every PNG or JPEG in it, sorted), or `-` for an
//! image on stdin. The neural detector is the default. Without `--detector`, the CLI loads
//! `detector.tptm` from the same directory as `--model`. `--detector classical` selects the
//! classical detector instead.
//!
//! Each detected line is printed as `[confidence] text`. With more than one input, each line
//! starts with the input name and a tab. With `--json`, output is one array of objects.
//! `--threshold` marks lines whose confidence is below the value: `[0.42 LOW] text` in text
//! output, and a `low_confidence` key in JSON. The exit code does not change.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use tpt_ocr::native::NativeBackend;
use tpt_ocr::recognize::CrnnRecognizer;
use tpt_ocr::{
    ClassicalDetector, DefaultDetector, DefaultPostprocessor, DefaultPreprocessor, Document, Line, OcrEngine,
    OcrImageOwned, TensorBackend,
};

/// Printable ASCII, 0x20 to 0x7E in code order. Class k maps to the k-th character (1-based).
const DEFAULT_CHARSET: &str = " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~";

struct Options {
    inputs: Vec<String>,
    model: String,
    charset: String,
    height: usize,
    max_width: usize,
    detector: Option<String>,
    json: bool,
    threshold: Option<f32>,
}

fn usage() -> &'static str {
    "usage: tpt-ocr <image|dir|-> ... --model <model.tptm> [--detector <model.tptm|classical>] [--charset <chars>] [--height <px>] [--max-width <px>] [--threshold <0..1>] [--json]\n       tpt-ocr fetch-model <crnn|crnn_int8|detector> [--dir <dir>]\n       tpt-ocr --version"
}

/// Writes `s` as a JSON string literal.
fn json_string(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Whether a line is below the `--threshold` value. Always false without a threshold.
fn is_low(confidence: f32, threshold: Option<f32>) -> bool {
    threshold.is_some_and(|t| confidence < t)
}

/// Adds one JSON object per line to `rows`. Boxes are in pixels. `file` adds a `"file"` key.
/// With a threshold, each object also gets `"low_confidence"`.
fn push_json_rows<'a>(
    lines: impl Iterator<Item = &'a Line>,
    file: Option<&str>,
    threshold: Option<f32>,
    rows: &mut Vec<String>,
) {
    for l in lines {
        let file_field = match file {
            Some(f) => format!("\"file\": {}, ", json_string(f)),
            None => String::new(),
        };
        let low_field = match threshold {
            Some(_) => format!(", \"low_confidence\": {}", is_low(l.confidence, threshold)),
            None => String::new(),
        };
        rows.push(format!(
            "  {{{file_field}\"text\": {}, \"confidence\": {:.4}, \"x\": {}, \"y\": {}, \"width\": {}, \"height\": {}{low_field}}}",
            json_string(&l.text),
            l.confidence,
            l.bbox.x,
            l.bbox.y,
            l.bbox.width,
            l.bbox.height
        ));
    }
}

fn print_json_rows(rows: &[String]) {
    if rows.is_empty() {
        println!("[]");
    } else {
        println!("[\n{}\n]", rows.join(",\n"));
    }
}

/// One thing to read: a file, or stdin (`-`).
enum Input {
    File(PathBuf),
    Stdin,
}

impl Input {
    fn label(&self) -> String {
        match self {
            Input::File(p) => p.display().to_string(),
            Input::Stdin => "<stdin>".to_string(),
        }
    }
}

/// Expands the arguments. `-` is stdin. A directory is every PNG or JPEG in it, sorted.
/// Anything else is a file.
fn expand_inputs(args: &[String]) -> Result<Vec<Input>, String> {
    let mut out = Vec::new();
    for arg in args {
        if arg == "-" {
            out.push(Input::Stdin);
        } else if Path::new(arg).is_dir() {
            let mut found = Vec::new();
            for entry in std::fs::read_dir(arg).map_err(|e| format!("reading {arg}: {e}"))? {
                let path = entry.map_err(|e| format!("reading {arg}: {e}"))?.path();
                let is_image = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.to_ascii_lowercase())
                    .is_some_and(|e| e == "png" || e == "jpg" || e == "jpeg");
                if path.is_file() && is_image {
                    found.push(path);
                }
            }
            if found.is_empty() {
                return Err(format!("no PNG or JPEG files in {arg}"));
            }
            found.sort();
            out.extend(found.into_iter().map(Input::File));
        } else {
            out.push(Input::File(PathBuf::from(arg)));
        }
    }
    Ok(out)
}

/// Where the detector comes from.
enum DetectorSource {
    Neural(PathBuf),
    Classical,
}

/// `--detector <path>` loads that model. `--detector classical` uses the classical
/// detector. Without the flag, the detector is `detector.tptm` next to the recogniser model.
fn detector_source(opts: &Options) -> Result<DetectorSource, String> {
    match opts.detector.as_deref() {
        Some("classical") => Ok(DetectorSource::Classical),
        Some(path) => Ok(DetectorSource::Neural(PathBuf::from(path))),
        None => {
            let path = Path::new(&opts.model).with_file_name("detector.tptm");
            if path.is_file() {
                Ok(DetectorSource::Neural(path))
            } else {
                Err(format!(
                    "no detector model at {}; pass --detector <model.tptm>, or --detector classical",
                    path.display()
                ))
            }
        }
    }
}

fn parse_args(args: &[String]) -> Result<Options, String> {
    let mut model = None;
    let mut charset = DEFAULT_CHARSET.to_string();
    let mut height = 32usize;
    let mut max_width = 512usize;
    let mut detector = None;
    let mut json = false;
    let mut threshold = None;
    let mut inputs = Vec::new();

    let mut it = args.iter();
    while let Some(arg) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or(format!("{name} needs a value"));
        match arg.as_str() {
            "--model" => model = Some(value("--model")?),
            "--charset" => charset = value("--charset")?,
            "--detector" => detector = Some(value("--detector")?),
            "--json" => json = true,
            "--threshold" => {
                let t: f32 = value("--threshold")?.parse().map_err(|_| "--threshold must be a number")?;
                if !(0.0..=1.0).contains(&t) {
                    return Err("--threshold must be between 0 and 1".into());
                }
                threshold = Some(t);
            }
            "--height" => height = value("--height")?.parse().map_err(|_| "--height must be a number")?,
            "--max-width" => {
                max_width = value("--max-width")?.parse().map_err(|_| "--max-width must be a number")?
            }
            s if s.starts_with("--") => return Err(format!("unknown option {s}")),
            s => inputs.push(s.to_string()),
        }
    }
    if inputs.is_empty() {
        return Err("no image given".into());
    }
    Ok(Options {
        inputs,
        model: model.ok_or("--model is required")?,
        charset,
        height,
        max_width,
        detector,
        json,
        threshold,
    })
}

fn build_engine(opts: &Options) -> Result<OcrEngine, String> {
    let bytes = std::fs::read(&opts.model).map_err(|e| format!("reading model: {e}"))?;

    let mut backend = NativeBackend::new();
    tpt_ocr::TensorBackend::load_model(&mut backend, &bytes).map_err(|e| e.to_string())?;
    let recognizer = CrnnRecognizer::new(backend, &opts.charset, opts.height, opts.max_width)
        .map_err(|e| e.to_string())?;

    let builder = OcrEngine::builder()
        .with_preprocessor(DefaultPreprocessor::new())
        .with_recognizer(recognizer)
        .with_post_processor(DefaultPostprocessor::new());
    let engine = match detector_source(opts)? {
        DetectorSource::Classical => builder.with_detector(ClassicalDetector::default()).build(),
        DetectorSource::Neural(path) => {
            let bytes = std::fs::read(&path).map_err(|e| format!("reading detector {}: {e}", path.display()))?;
            let mut backend = NativeBackend::new();
            backend.load_model(&bytes).map_err(|e| e.to_string())?;
            builder.with_detector(DefaultDetector::new(backend)).build()
        }
    }
    .map_err(|e| e.to_string())?;
    Ok(engine)
}

fn process_input(engine: &OcrEngine, input: &Input) -> Result<Document, String> {
    let image = match input {
        Input::File(path) => OcrImageOwned::from_file(path).map_err(|e| e.to_string())?,
        Input::Stdin => {
            let mut bytes = Vec::new();
            std::io::stdin().read_to_end(&mut bytes).map_err(|e| format!("reading stdin: {e}"))?;
            OcrImageOwned::from_bytes(&bytes).map_err(|e| e.to_string())?
        }
    };
    engine.process(&image.view()).map_err(|e| e.to_string())
}

fn run(opts: &Options) -> Result<(), String> {
    let inputs = expand_inputs(&opts.inputs)?;
    let engine = build_engine(opts)?;
    let multi = inputs.len() > 1;

    let mut json_rows = Vec::new();
    let mut failed = 0usize;
    for input in &inputs {
        let label = input.label();
        let doc = match process_input(&engine, input) {
            Ok(doc) => doc,
            Err(msg) => {
                eprintln!("error: {label}: {msg}");
                failed += 1;
                continue;
            }
        };
        if opts.json {
            let file = multi.then_some(label.as_str());
            push_json_rows(doc.lines(), file, opts.threshold, &mut json_rows);
        } else {
            let prefix = if multi { format!("{label}\t") } else { String::new() };
            for line in doc.lines() {
                let flag = if is_low(line.confidence, opts.threshold) { " LOW" } else { "" };
                println!("{prefix}[{:.2}{flag}] {}", line.confidence, line.text);
            }
        }
    }
    if opts.json {
        print_json_rows(&json_rows);
    }
    if failed > 0 {
        return Err(format!("{failed} of {} input(s) failed", inputs.len()));
    }
    Ok(())
}

/// `tpt-ocr fetch-model <crnn|crnn_int8|detector> [--dir <dir>] [--release <tag>] [--base-url <url>]`
fn fetch_model_usage() -> &'static str {
    "usage: tpt-ocr fetch-model <crnn|crnn_int8|detector> [--dir <dir>] [--release <tag>] [--base-url <url>]\n\
     downloads a released model, checks it against SHA256SUMS, and writes it to --dir (default models)"
}

fn fetch_model_cli(args: &[String]) -> ExitCode {
    use tpt_ocr::fetch::{fetch_model, FetchOptions, FetchOutcome};

    let mut options = FetchOptions::default();
    let mut name = None;
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        let mut value = |flag: &str| it.next().cloned().ok_or(format!("{flag} needs a value"));
        let parsed = match arg.as_str() {
            "-h" | "--help" => {
                println!("{}", fetch_model_usage());
                return ExitCode::SUCCESS;
            }
            "--dir" => value("--dir").map(|v| options.dir = PathBuf::from(v)),
            "--release" => value("--release").map(|v| options.release = v),
            "--base-url" => value("--base-url").map(|v| options.base_url = v),
            s if s.starts_with("--") => Err(format!("unknown option {s}")),
            s if name.is_none() => {
                name = Some(s.to_string());
                Ok(())
            }
            s => Err(format!("unexpected argument {s}")),
        };
        if let Err(msg) = parsed {
            eprintln!("error: {msg}");
            eprintln!("{}", fetch_model_usage());
            return ExitCode::from(2);
        }
    }
    let Some(name) = name else {
        eprintln!("error: fetch-model needs a model name");
        eprintln!("{}", fetch_model_usage());
        return ExitCode::from(2);
    };
    options.name = name;
    match fetch_model(&options) {
        Ok(FetchOutcome::Downloaded(path)) => {
            println!("downloaded and verified {}", path.display());
            ExitCode::SUCCESS
        }
        Ok(FetchOutcome::UpToDate(path)) => {
            println!("already up to date: {}", path.display());
            ExitCode::SUCCESS
        }
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("fetch-model") {
        return fetch_model_cli(&args[1..]);
    }
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{}", usage());
        return ExitCode::SUCCESS;
    }
    if args.iter().any(|a| a == "--version") {
        println!("tpt-ocr {}", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }
    let opts = match parse_args(&args) {
        Ok(o) => o,
        Err(msg) => {
            eprintln!("error: {msg}");
            eprintln!("{}", usage());
            return ExitCode::from(2);
        }
    };
    match run(&opts) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
