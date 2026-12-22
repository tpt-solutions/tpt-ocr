// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! tpt-ocr: a modular, pure-Rust OCR engine.
//!
//! The core pipeline is `no_std + alloc`. Enable the `std` feature for file
//! loading and the `image` crate integration.

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod ctc;
pub mod detect;
pub mod engine;
#[cfg(feature = "std")]
pub mod fetch;
pub mod error;
pub mod image;
pub mod layout;
pub mod native;
pub mod postprocess;
pub mod preprocess;
pub mod recognize;
pub mod synth;
pub mod tensor;
pub mod traits;
pub mod types;

pub use crate::detect::{ClassicalDetector, DefaultDetector};
pub use crate::engine::{OcrEngine, OcrEngineBuilder};
pub use crate::error::OcrError;
pub use crate::image::{OcrImage, OcrImageOwned};
pub use crate::postprocess::DefaultPostprocessor;
pub use crate::preprocess::DefaultPreprocessor;
pub use crate::tensor::{Tensor, TensorBackend};
pub use crate::traits::{Detector, PostProcessor, Prepared, Preprocessor, Recognizer};
pub use crate::types::{Document, Line, Point, Rect, TextRegion};
