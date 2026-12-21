// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Sauvola adaptive thresholding.
//!
//! Sauvola & Pietikäinen, "Adaptive document image binarization", Pattern
//! Recognition 33(2), 2000 (first published as a 1995 ICDAR paper). For each
//! pixel the threshold is
//!
//! `T = m * (1 + k * (s / R - 1))`
//!
//! where `m` and `s` are the mean and standard deviation of a local window, `k`
//! controls sensitivity, and `R` is the dynamic range of the standard deviation.
//! Local sums come from integral images, so cost does not depend on window size.

use alloc::vec::Vec;

use crate::image::{OcrImage, OcrImageOwned};

/// Sauvola parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sauvola {
    /// Odd side length of the square window, in pixels.
    pub window: usize,
    /// Sensitivity `k`, typically in `[0.2, 0.5]`.
    pub k: f64,
    /// Dynamic range `R` of the standard deviation (128 for 8-bit images).
    pub r: f64,
}

impl Default for Sauvola {
    fn default() -> Self {
        Self { window: 15, k: 0.34, r: 128.0 }
    }
}

impl Sauvola {
    /// Binarizes a single-channel image. Ink becomes `0`, background `255`.
    pub fn binarize(&self, gray: &OcrImage) -> OcrImageOwned {
        binarize(gray, self)
    }
}

/// Binarizes a single-channel image with Sauvola thresholding.
///
/// Pixels at or below the local threshold become ink (`0`). Others become `255`.
/// A window size of `0` is treated as `1`. Even sizes round up to the next odd size.
pub fn binarize(gray: &OcrImage, params: &Sauvola) -> OcrImageOwned {
    debug_assert_eq!(gray.channels(), 1, "binarize expects a single-channel image");
    let (w, h) = (gray.width(), gray.height());
    let window = params.window.max(1) | 1;
    let half = window / 2;

    // Integral images with one extra row and column of zeros.
    let iw = w + 1;
    let mut sum: Vec<u64> = alloc::vec![0; iw * (h + 1)];
    let mut sum_sq: Vec<u64> = alloc::vec![0; iw * (h + 1)];
    for y in 0..h {
        let row = gray.row(y).expect("row index is within height");
        let mut row_sum = 0u64;
        let mut row_sq = 0u64;
        for (x, &px) in row.iter().enumerate() {
            let v = px as u64;
            row_sum += v;
            row_sq += v * v;
            let above = y * iw + x + 1;
            let here = (y + 1) * iw + x + 1;
            sum[here] = sum[above] + row_sum;
            sum_sq[here] = sum_sq[above] + row_sq;
        }
    }

    let rect_sum = |table: &[u64], x0: usize, y0: usize, x1: usize, y1: usize| -> u64 {
        // Inclusive bounds (x0, y0) to (x1, y1).
        table[(y1 + 1) * iw + x1 + 1] + table[y0 * iw + x0]
            - table[y0 * iw + x1 + 1]
            - table[(y1 + 1) * iw + x0]
    };

    let mut out: Vec<u8> = Vec::with_capacity(w * h);
    for y in 0..h {
        let row = gray.row(y).expect("row index is within height");
        let y0 = y.saturating_sub(half);
        let y1 = (y + half).min(h - 1);
        for (x, &px) in row.iter().enumerate() {
            let x0 = x.saturating_sub(half);
            let x1 = (x + half).min(w - 1);
            let n = ((x1 - x0 + 1) * (y1 - y0 + 1)) as f64;
            let mean = rect_sum(&sum, x0, y0, x1, y1) as f64 / n;
            let mean_sq = rect_sum(&sum_sq, x0, y0, x1, y1) as f64 / n;
            let var = (mean_sq - mean * mean).max(0.0);
            let std = libm::sqrt(var);
            let threshold = mean * (1.0 + params.k * (std / params.r - 1.0));
            let is_ink = (px as f64) <= threshold;
            out.push(if is_ink { 0 } else { 255 });
        }
    }
    OcrImageOwned::from_parts(out, w, h, 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn dark_stroke_on_light_background_becomes_ink() {
        // 9x9 light background with a dark vertical stroke in column 4.
        let mut data = vec![230u8; 81];
        for y in 0..9 {
            data[y * 9 + 4] = 20;
        }
        let img = OcrImage::new(&data, 9, 9, 9, 1).unwrap();
        let out = binarize(&img, &Sauvola { window: 5, k: 0.34, r: 128.0 });
        let bytes = out.as_bytes();
        for y in 0..9 {
            assert_eq!(bytes[y * 9 + 4], 0, "stroke pixel should be ink");
            assert_eq!(bytes[y * 9], 255, "background should be white");
        }
    }

    #[test]
    fn uniform_image_is_all_background() {
        let data = vec![128u8; 25];
        let img = OcrImage::new(&data, 5, 5, 5, 1).unwrap();
        let out = binarize(&img, &Sauvola::default());
        assert!(out.as_bytes().iter().all(|&b| b == 255));
    }

    #[test]
    fn handles_uneven_illumination() {
        // A bright half and a dim half. Each half has its own dark stroke.
        // A global threshold would lose the stroke in the dim half.
        let (w, h) = (20usize, 8usize);
        let mut data = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                data[y * w + x] = if x < 10 { 200 } else { 100 };
            }
        }
        data[3 * w + 3] = 60; // stroke in the bright half
        data[3 * w + 15] = 40; // stroke in the dim half
        let img = OcrImage::new(&data, w, h, w, 1).unwrap();
        let out = binarize(&img, &Sauvola { window: 7, k: 0.34, r: 128.0 });
        assert_eq!(out.as_bytes()[3 * w + 3], 0);
        assert_eq!(out.as_bytes()[3 * w + 15], 0);
        assert_eq!(out.as_bytes()[3 * w + 8], 255);
    }
}
