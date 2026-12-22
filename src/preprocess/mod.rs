// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Stage 1: grayscale conversion, binarization, and deskew.

pub mod deskew;
pub mod grayscale;
pub mod sauvola;

use crate::error::OcrError;
use crate::image::OcrImage;
use crate::traits::{Preprocessor, Prepared};

pub use deskew::{estimate_skew_deg, rotate_deg, Deskew};
pub use grayscale::to_gray;
pub use sauvola::{binarize, Sauvola};

/// Grayscale, then Sauvola binarization, then projection-profile deskew.
///
/// Returns the binarized image (ink `0`, background `255`) for the detector,
/// and the grayscale image for the recognizer. Both are deskewed by the same angle.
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
    fn process(&self, image: &OcrImage) -> Result<Prepared, OcrError> {
        let gray = to_gray(image);
        let binary = self.sauvola.binarize(&gray.view());
        let angle = match self.deskew {
            None => 0.0,
            Some(cfg) => estimate_skew_deg(&binary.view(), &cfg),
        };
        if angle == 0.0 {
            Ok(Prepared { binary, gray })
        } else {
            Ok(Prepared {
                binary: rotate_deg(&binary.view(), angle),
                gray: rotate_deg(&gray.view(), angle),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn gray_output_keeps_grey_levels_and_binary_is_binary() {
        let data = vec![100u8; 64 * 64];
        let img = OcrImage::new(&data, 64, 64, 64, 1).unwrap();
        let prepared = DefaultPreprocessor::new().process(&img).unwrap();
        assert_eq!(prepared.gray.view().pixel(10, 10), Some(&[100u8][..]));
        let bin = prepared.binary.view().pixel(10, 10).unwrap()[0];
        assert!(bin == 0 || bin == 255);
    }
}
