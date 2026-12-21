// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Stage 1: grayscale conversion, binarization, and deskew.

pub mod deskew;
pub mod grayscale;
pub mod sauvola;

use crate::error::OcrError;
use crate::image::{OcrImage, OcrImageOwned};
use crate::traits::Preprocessor;

pub use deskew::{estimate_skew_deg, rotate_deg, Deskew};
pub use grayscale::to_gray;
pub use sauvola::{binarize, Sauvola};

/// Grayscale, then Sauvola binarization, then projection-profile deskew.
///
/// The output is a single-channel image where ink is `0` and background is `255`.
#[derive(Debug, Clone, Copy, Default)]
pub struct DefaultPreprocessor {
    /// Binarization parameters.
    pub sauvola: Sauvola,
    /// Deskew parameters. `None` disables deskew.
    pub deskew: Option<Deskew>,
}

impl DefaultPreprocessor {
    /// Default settings: Sauvola with a 15 px window, deskew within ±5 degrees.
    pub fn new() -> Self {
        Self { sauvola: Sauvola::default(), deskew: Some(Deskew::default()) }
    }
}

impl Preprocessor for DefaultPreprocessor {
    fn process(&self, image: &OcrImage) -> Result<OcrImageOwned, OcrError> {
        let gray = to_gray(image);
        let binary = self.sauvola.binarize(&gray.view());
        match self.deskew {
            None => Ok(binary),
            Some(cfg) => {
                let angle = estimate_skew_deg(&binary.view(), &cfg);
                if angle == 0.0 {
                    Ok(binary)
                } else {
                    Ok(rotate_deg(&binary.view(), angle))
                }
            }
        }
    }
}
