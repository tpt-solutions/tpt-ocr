// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Neural text detector: a segmentation network run through a [`TensorBackend`].
//!
//! The network produces a per-pixel text probability map (in the style of DB,
//! Liao et al. 2020). The map is thresholded, then traced with the same
//! contour code as [`ClassicalDetector`](super::ClassicalDetector).
//!
//! Input: a single-channel binarised image (ink below 128), the same as the
//! classical detector. It is scaled to `[0, 1]` and padded to a multiple of 4
//! with paper (255). The network's output is cropped back to the image size.

use alloc::vec;
use alloc::vec::Vec;

use crate::detect::{merge_into_lines, regions_from_mask};
use crate::error::OcrError;
use crate::image::OcrImage;
use crate::tensor::{Tensor, TensorBackend};
use crate::traits::Detector;
use crate::types::TextRegion;

/// Detector backed by a segmentation model. Implements [`Detector`].
#[derive(Debug, Clone)]
pub struct DefaultDetector<B: TensorBackend> {
    backend: B,
    /// Probability above which a pixel counts as text.
    pub threshold: f32,
    /// Smallest accepted region width, in pixels.
    pub min_width: usize,
    /// Smallest accepted region height, in pixels.
    pub min_height: usize,
    /// Tolerance for polygon simplification, in pixels.
    pub simplify_epsilon: f64,
}

impl<B: TensorBackend> DefaultDetector<B> {
    /// Creates a detector. The backend must already hold the model.
    pub fn new(backend: B) -> Self {
        Self { backend, threshold: 0.5, min_width: 4, min_height: 4, simplify_epsilon: 1.0 }
    }

    /// Returns the probability map (row-major, `width * height`) for `image`.
    pub fn probability_map(&self, image: &OcrImage) -> Result<Vec<f32>, OcrError> {
        if image.channels() != 1 {
            return Err(OcrError::InvalidChannels(image.channels()));
        }
        let (w, h) = (image.width(), image.height());
        let (pw, ph) = (round_up4(w), round_up4(h));
        let mut data = vec![1.0f32; pw * ph];
        for y in 0..h {
            let row = image.row(y).expect("row in range");
            for x in 0..w {
                data[y * pw + x] = row[x] as f32 / 255.0;
            }
        }
        let input = Tensor::new(vec![1, 1, ph, pw], data)?;
        let out = self.backend.run_inference(&input)?;
        if out.shape() != [1, 1, ph, pw] {
            return Err(OcrError::Backend("detector output shape mismatch"));
        }
        let src = out.data();
        let mut map = Vec::with_capacity(w * h);
        for y in 0..h {
            map.extend_from_slice(&src[y * pw..y * pw + w]);
        }
        Ok(map)
    }
}

fn round_up4(v: usize) -> usize {
    v.div_ceil(4) * 4
}

impl<B: TensorBackend> Detector for DefaultDetector<B> {
    fn detect(&self, image: &OcrImage) -> Result<Vec<TextRegion>, OcrError> {
        let (w, h) = (image.width(), image.height());
        let map = self.probability_map(image)?;
        let mask: Vec<u8> = map.iter().map(|&p| (p > self.threshold) as u8).collect();
        Ok(merge_into_lines(regions_from_mask(&mask, w, h, self.min_width, self.min_height, self.simplify_epsilon)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::{Layer, NativeBackend};
    use alloc::vec;

    /// A network that outputs 1 for every pixel whose input is dark.
    fn dark_detector() -> NativeBackend {
        NativeBackend::from_layers(vec![
            // ink 0 -> 1 after the affine map, paper 1 -> 0.
            Layer::Conv2d {
                in_c: 1, out_c: 1, kh: 1, kw: 1, sh: 1, sw: 1, ph: 0, pw: 0,
                weight: vec![-40.0], bias: vec![20.0],
            },
            Layer::Sigmoid,
        ])
    }

    #[test]
    fn finds_dark_blocks() {
        let mut data = vec![255u8; 10 * 9];
        for y in 2..5 {
            for x in 1..6 {
                data[y * 10 + x] = 0;
            }
        }
        let img = OcrImage::new(&data, 10, 9, 10, 1).unwrap();
        let mut det = DefaultDetector::new(dark_detector());
        det.min_height = 1; // the block is only 3 px tall
        let regions = det.detect(&img).unwrap();
        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0].bbox, crate::types::Rect::new(1, 2, 5, 3));
    }

    #[test]
    fn output_is_cropped_to_image_size() {
        // 10x9 pads to 12x12; the map must come back as 10x9.
        let data = vec![255u8; 10 * 9];
        let img = OcrImage::new(&data, 10, 9, 10, 1).unwrap();
        let map = DefaultDetector::new(dark_detector()).probability_map(&img).unwrap();
        assert_eq!(map.len(), 90);
    }

    #[test]
    fn rejects_colour_input() {
        let data = vec![0u8; 12];
        let img = OcrImage::new(&data, 2, 2, 6, 3).unwrap();
        assert_eq!(
            DefaultDetector::new(dark_detector()).detect(&img),
            Err(OcrError::InvalidChannels(3))
        );
    }
}
