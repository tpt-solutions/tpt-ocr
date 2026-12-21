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
//! No trained weights are bundled. Model training is tracked separately.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::ctc::greedy_decode;
use crate::error::OcrError;
use crate::image::OcrImage;
use crate::tensor::{Tensor, TensorBackend};
use crate::traits::Recognizer;
use crate::types::{Line, TextRegion};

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

    /// Crops and resizes a region to the network input. Uses nearest-neighbour sampling.
    fn prepare(&self, image: &OcrImage, region: &TextRegion) -> Result<Tensor, OcrError> {
        let b = region.bbox;
        let crop = image.sub_image(b.x, b.y, b.width, b.height)?;
        let ch = crop.channels() as usize;
        let scale = self.input_height as f64 / b.height as f64;
        let out_w = ((b.width as f64 * scale) as usize).clamp(1, self.max_width);
        let (oh, ow) = (self.input_height, out_w);

        let mut data = vec![0f32; oh * ow];
        for oy in 0..oh {
            let sy = (oy * b.height / oh).min(b.height - 1);
            let row = crop.row(sy).expect("row in range");
            for ox in 0..ow {
                let sx = (ox * b.width / ow).min(b.width - 1);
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
            let decoded = greedy_decode(&logits, 0)?;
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
