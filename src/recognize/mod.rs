// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Stage 3: transcription.
//!
//! [`CrnnRecognizer`] runs any [`TensorBackend`] holding a CRNN-style model
//! (convolutional features, a sequence model, then CTC). It takes the input
//! as a `[1, 1, H, W]` tensor of values in `[0, 1]` and decodes the
//! `[T, C]` output with greedy CTC. Class `0` is the blank. Class `k` maps to
//! `charset[k - 1]`.
//!
//! Trained models are loaded at run time. See `models/` and the release notes for the files.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::ctc::greedy_decode_biased;
use crate::error::OcrError;
use crate::image::OcrImage;
use crate::tensor::{Tensor, TensorBackend};
use crate::traits::Recognizer;
use crate::types::{Line, Rect, TextRegion};

/// Paper margin added on each side of a region before recognition, in pixels.
/// Training lines have 6 to 17 px of paper either side of the text.
pub const HORIZONTAL_MARGIN: usize = 8;

/// Added to the space class's logit before decoding. The recogniser under-produces spaces
/// between words after the random-token fine-tune. Tuned on the synthetic validation set
/// (CER 0.0022 -> 0.0020, exact 0.9820 -> 0.9825 at 2.0). Larger values fix more spaces on
/// the 40-page fixture but did not improve the synthetic set (3.0: exact 0.9815).
pub const SPACE_BIAS: f32 = 2.0;

/// Recognizer that runs a CRNN-style model through a [`TensorBackend`].
#[derive(Debug)]
pub struct CrnnRecognizer<B: TensorBackend> {
    backend: B,
    charset: Vec<char>,
    input_height: usize,
    max_width: usize,
}

impl<B: TensorBackend> CrnnRecognizer<B> {
    /// Creates a recognizer. `charset` lists the output characters, in class order from 1.
    ///
    /// The backend must already hold the model. `input_height` is the fixed
    /// height of the network input. `max_width` caps the input width.
    pub fn new(backend: B, charset: &str, input_height: usize, max_width: usize) -> Result<Self, OcrError> {
        let charset: Vec<char> = charset.chars().collect();
        if charset.is_empty() {
            return Err(OcrError::Config("charset is empty"));
        }
        if input_height == 0 || max_width == 0 {
            return Err(OcrError::Config("input size must be non-zero"));
        }
        Ok(Self { backend, charset, input_height, max_width })
    }

    /// Prepares a region as network input.
    ///
    /// The network was trained with text at its natural size, one pixel per pixel.
    /// So the region is not stretched vertically. It is centred in the input height,
    /// cropped or padded with paper. Only a region wider than `max_width` is squeezed
    /// horizontally. Nearest-neighbour sampling.
    fn prepare(&self, image: &OcrImage, region: &TextRegion) -> Result<Tensor, OcrError> {
        // Widen the crop by a paper margin on each side, as in the training lines.
        let r = region.bbox;
        let x0 = r.x.saturating_sub(HORIZONTAL_MARGIN);
        let x1 = (r.x + r.width + HORIZONTAL_MARGIN).min(image.width()).max(x0 + 1);
        let b = Rect::new(x0, r.y, x1 - x0, r.height);
        let crop = image.sub_image(b.x, b.y, b.width, b.height)?;
        let ch = crop.channels() as usize;
        let (oh, ow) = (self.input_height, b.width.clamp(1, self.max_width));
        let sx_scale = ow as f64 / b.width.max(1) as f64;
        // Source row that lands on output row 0 (negative means paper above the region).
        let top = (oh as isize - b.height as isize) / 2;

        let mut data = vec![1f32; oh * ow]; // paper
        for oy in 0..oh {
            let sy = oy as isize - top;
            if sy < 0 || sy >= b.height as isize {
                continue;
            }
            let row = crop.row(sy as usize).expect("row in range");
            for ox in 0..ow {
                let sx = (((ox as f64 + 0.5) / sx_scale) as usize).min(b.width - 1);
                let px = &row[sx * ch..sx * ch + ch];
                let sum: u32 = px.iter().map(|&v| v as u32).sum();
                data[oy * ow + ox] = (sum as f32 / ch as f32) / 255.0;
            }
        }
        Tensor::new(vec![1, 1, oh, ow], data)
    }
}

impl<B: TensorBackend> Recognizer for CrnnRecognizer<B> {
    fn recognize(&self, image: &OcrImage, regions: &[TextRegion]) -> Result<Vec<Line>, OcrError> {
        let mut lines = Vec::new();
        for region in regions {
            let input = self.prepare(image, region)?;
            let logits = self.backend.run_inference(&input)?;
            // Class k is charset[k - 1], so the space class is its position plus one.
            let space = self.charset.iter().position(|&c| c == ' ').map(|k| (k + 1, SPACE_BIAS));
            let decoded = greedy_decode_biased(&logits, 0, space)?;
            if decoded.labels.is_empty() {
                continue;
            }
            let mut text = String::new();
            for &label in &decoded.labels {
                let ch = label
                    .checked_sub(1)
                    .and_then(|k| self.charset.get(k))
                    .ok_or(OcrError::Backend("class index outside charset"))?;
                text.push(*ch);
            }
            lines.push(Line { text, confidence: decoded.confidence, bbox: region.bbox });
        }
        Ok(lines)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Point, Rect};
    use alloc::vec;

    /// Backend that ignores its input and returns fixed logits for "ab".
    struct Fixed;
    impl TensorBackend for Fixed {
        fn load_model(&mut self, _: &[u8]) -> Result<(), OcrError> {
            Ok(())
        }
        fn run_inference(&self, input: &Tensor) -> Result<Tensor, OcrError> {
            assert_eq!(input.shape()[0..2], [1, 1]);
            // Classes: 0 blank, 1 'a', 2 'b'. Steps: a, blank, b.
            let steps = [1usize, 0, 2];
            let mut data = vec![0f32; steps.len() * 3];
            for (t, &c) in steps.iter().enumerate() {
                data[t * 3 + c] = 5.0;
            }
            Tensor::new(vec![steps.len(), 3], data)
        }
    }

    #[test]
    fn decodes_region_through_charset() {
        let img_data = vec![0u8; 40 * 20];
        let img = OcrImage::new(&img_data, 40, 20, 40, 1).unwrap();
        let region = TextRegion {
            polygon: vec![Point { x: 0, y: 0 }],
            bbox: Rect::new(0, 0, 40, 20),
        };
        let rec = CrnnRecognizer::new(Fixed, "ab", 32, 256).unwrap();
        let lines = rec.recognize(&img, &[region]).unwrap();
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].text, "ab");
    }

    #[test]
    fn rejects_empty_charset() {
        assert!(CrnnRecognizer::new(Fixed, "", 32, 256).is_err());
    }
}
