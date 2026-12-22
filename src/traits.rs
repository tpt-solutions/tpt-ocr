// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The four pipeline stages. Each stage is a trait, so any stage can be replaced.

use alloc::vec::Vec;

use crate::error::OcrError;
use crate::image::{OcrImage, OcrImageOwned};
use crate::types::{Document, Line, TextRegion};

/// Output of stage 1: two images with the same geometry (same deskew, same size).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Prepared {
    /// Single-channel binarized image (ink `0`, paper `255`). Input to the detector.
    pub binary: OcrImageOwned,
    /// Single-channel grayscale image. Input to the recognizer, which was trained on grayscale.
    pub gray: OcrImageOwned,
}

/// Stage 1: classical image preparation (grayscale, binarize, deskew).
pub trait Preprocessor {
    /// Produces the binarized and grayscale versions of the input.
    fn process(&self, image: &OcrImage) -> Result<Prepared, OcrError>;
}

/// Stage 2: localisation of text regions.
pub trait Detector {
    /// Finds text regions in the prepared image.
    fn detect(&self, image: &OcrImage) -> Result<Vec<TextRegion>, OcrError>;
}

/// Stage 3: transcription of each region.
pub trait Recognizer {
    /// Transcribes each region. Returns one [`Line`] per region that yields text.
    fn recognize(&self, image: &OcrImage, regions: &[TextRegion]) -> Result<Vec<Line>, OcrError>;
}

/// Stage 4: layout and cleanup.
pub trait PostProcessor {
    /// Orders lines into reading order and cleans their text.
    fn process(&self, lines: Vec<Line>) -> Result<Document, OcrError>;
}
