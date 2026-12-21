// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Projection-profile deskew.
//!
//! For a candidate angle `θ`, every ink pixel `(x, y)` is projected onto the
//! axis perpendicular to the text direction, `p = y cos θ − x sin θ`. When `θ`
//! matches the page skew, the lines of text collapse onto a few bins. The
//! angle that maximises the sum of squared bin counts is the skew.
//! (Baird, "The skew angle of printed documents", 1987.)

use alloc::vec::Vec;

use crate::image::{OcrImage, OcrImageOwned};

/// Deskew search parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Deskew {
    /// Search range is `[-max_angle_deg, +max_angle_deg]`.
    pub max_angle_deg: f64,
    /// Angular step of the search, in degrees.
    pub step_deg: f64,
    /// Upper bound on ink pixels used for scoring. Larger images are subsampled.
    pub max_samples: usize,
}

impl Default for Deskew {
    fn default() -> Self {
        Self { max_angle_deg: 5.0, step_deg: 0.25, max_samples: 20_000 }
    }
}

/// Estimates the skew of a binarized image (ink is `< 128`), in degrees.
///
/// A positive result means the text slopes down to the right. Passing the result
/// to [`rotate_deg`] straightens the text. Returns `0.0` if there is no ink.
pub fn estimate_skew_deg(binary: &OcrImage, cfg: &Deskew) -> f64 {
    let (w, h) = (binary.width(), binary.height());
    let ch = binary.channels() as usize;

    let total: usize = (0..h)
        .map(|y| binary.row(y).expect("row in range").chunks_exact(ch).filter(|p| p[0] < 128).count())
        .sum();
    if total == 0 {
        return 0.0;
    }
    let stride = (total / cfg.max_samples.max(1)).max(1);

    let mut pts: Vec<(f64, f64)> = Vec::with_capacity(total.min(cfg.max_samples.max(1)) + 1);
    let mut seen = 0usize;
    for y in 0..h {
        let row = binary.row(y).expect("row in range");
        for (x, px) in row.chunks_exact(ch).enumerate() {
            if px[0] < 128 {
                if seen.is_multiple_of(stride) {
                    pts.push((x as f64, y as f64));
                }
                seen += 1;
            }
        }
    }

    let span = (w + h) as f64;
    let bins = 2 * (w + h) + 1;
    let mut hist: Vec<u32> = alloc::vec![0; bins];

    let steps = libm::round(cfg.max_angle_deg / cfg.step_deg) as i64;
    let mut best_angle = 0.0f64;
    let mut best_score = 0u64;
    let mut best_set = false;

    for i in -steps..=steps {
        let angle = i as f64 * cfg.step_deg;
        let rad = angle.to_radians();
        let (s, c) = (libm::sin(rad), libm::cos(rad));
        hist.iter_mut().for_each(|b| *b = 0);
        for &(x, y) in &pts {
            let p = y * c - x * s;
            let idx = ((p + span) as usize).min(bins - 1);
            hist[idx] += 1;
        }
        let score: u64 = hist.iter().map(|&n| (n as u64) * (n as u64)).sum();
        let better = !best_set
            || score > best_score
            || (score == best_score && angle.abs() < best_angle.abs());
        if better {
            best_score = score;
            best_angle = angle;
            best_set = true;
        }
    }
    best_angle
}

/// Rotates an image about its centre by `angle_deg`, keeping its size.
///
/// Uses nearest-neighbour sampling. Pixels that map outside the source are
/// filled with `255` (white). Binary images stay binary.
pub fn rotate_deg(img: &OcrImage, angle_deg: f64) -> OcrImageOwned {
    let (w, h) = (img.width(), img.height());
    let ch = img.channels() as usize;
    let rad = angle_deg.to_radians();
    let (s, c) = (libm::sin(rad), libm::cos(rad));
    let (cx, cy) = ((w as f64 - 1.0) / 2.0, (h as f64 - 1.0) / 2.0);

    let mut out: Vec<u8> = alloc::vec![255u8; w * h * ch];
    for y in 0..h {
        let dy = y as f64 - cy;
        for x in 0..w {
            let dx = x as f64 - cx;
            // Inverse of the forward map (x', y') = (x c + y s, -x s + y c).
            let sx = libm::round(dx * c - dy * s + cx);
            let sy = libm::round(dx * s + dy * c + cy);
            if sx < 0.0 || sy < 0.0 || sx >= w as f64 || sy >= h as f64 {
                continue;
            }
            let src = img.pixel(sx as usize, sy as usize).expect("in bounds");
            let dst = (y * w + x) * ch;
            out[dst..dst + ch].copy_from_slice(src);
        }
    }
    OcrImageOwned::from_parts(out, w, h, img.channels())
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    /// Draws slanted horizontal text lines with the given slope in degrees.
    fn slanted_lines(w: usize, h: usize, slope_deg: f64) -> Vec<u8> {
        let mut data = vec![255u8; w * h];
        let t = libm::tan(slope_deg.to_radians());
        for line in 0..4 {
            for x in 0..w {
                let y = libm::round(line as f64 * 20.0 + 20.0 + x as f64 * t);
                if y >= 0.0 && (y as usize) < h {
                    for dy in 0..2 {
                        let yy = y as usize + dy;
                        if yy < h {
                            data[yy * w + x] = 0;
                        }
                    }
                }
            }
        }
        data
    }

    #[test]
    fn detects_positive_skew() {
        let data = slanted_lines(200, 120, 3.0);
        let img = OcrImage::new(&data, 200, 120, 200, 1).unwrap();
        let angle = estimate_skew_deg(&img, &Deskew::default());
        assert!((angle - 3.0).abs() <= 0.26, "estimated {angle}");
    }

    #[test]
    fn rotation_straightens_text() {
        let data = slanted_lines(200, 120, -4.0);
        let img = OcrImage::new(&data, 200, 120, 200, 1).unwrap();
        let before = estimate_skew_deg(&img, &Deskew::default());
        assert!((before + 4.0).abs() <= 0.26, "before {before}");

        let fixed = rotate_deg(&img, before);
        let after = estimate_skew_deg(&fixed.view(), &Deskew::default());
        assert!(after.abs() <= 0.26, "after {after}");
    }

    #[test]
    fn blank_image_has_zero_skew() {
        let data = vec![255u8; 50 * 50];
        let img = OcrImage::new(&data, 50, 50, 50, 1).unwrap();
        assert_eq!(estimate_skew_deg(&img, &Deskew::default()), 0.0);
    }
}
