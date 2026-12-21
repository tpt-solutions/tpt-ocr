// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Stage 2: text localisation.
//!
//! [`ClassicalDetector`] is the neural-network-free baseline. It joins nearby
//! ink into text blobs with morphological closing, traces each blob's outer
//! border, simplifies it, and reports its bounding box.

pub mod contour;
pub mod neural;

use alloc::vec;
use alloc::vec::Vec;

use crate::error::OcrError;
use crate::image::OcrImage;
use crate::traits::Detector;
use crate::types::{Point, Rect, TextRegion};

pub use contour::{find_contours, Contour};
pub use neural::DefaultDetector;

/// Classical text-blob detector. Implements [`Detector`].
///
/// Input must be a single-channel binarized image with ink below 128.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClassicalDetector {
    /// Largest background gap, in pixels, that is closed horizontally (joins characters into words).
    pub horizontal_gap: usize,
    /// Largest background gap, in pixels, that is closed vertically (joins lines of a block).
    pub vertical_gap: usize,
    /// Smallest accepted region width, in pixels.
    pub min_width: usize,
    /// Smallest accepted region height, in pixels.
    pub min_height: usize,
    /// Tolerance for polygon simplification, in pixels.
    pub simplify_epsilon: f64,
}

impl Default for ClassicalDetector {
    fn default() -> Self {
        Self {
            horizontal_gap: 8,
            vertical_gap: 2,
            min_width: 4,
            min_height: 4,
            simplify_epsilon: 1.0,
        }
    }
}

impl Detector for ClassicalDetector {
    fn detect(&self, image: &OcrImage) -> Result<Vec<TextRegion>, OcrError> {
        if image.channels() != 1 {
            return Err(OcrError::InvalidChannels(image.channels()));
        }
        let (w, h) = (image.width(), image.height());
        let mut mask = vec![0u8; w * h];
        for y in 0..h {
            let row = image.row(y).expect("row in range");
            for x in 0..w {
                mask[y * w + x] = (row[x] < 128) as u8;
            }
        }

        close_rows(&mut mask, w, h, self.horizontal_gap);
        close_cols(&mut mask, w, h, self.vertical_gap);

        Ok(regions_from_mask(&mask, w, h, self.min_width, self.min_height, self.simplify_epsilon))
    }
}

/// Turns a binary mask (non-zero is text) into text regions.
///
/// Each outer border gives one region, with its bounding box and a simplified
/// polygon. Regions smaller than `min_width` x `min_height` are dropped.
pub fn regions_from_mask(
    mask: &[u8],
    width: usize,
    height: usize,
    min_width: usize,
    min_height: usize,
    simplify_epsilon: f64,
) -> Vec<TextRegion> {
    let mut regions = Vec::new();
    for c in find_contours(width, height, mask) {
        if c.is_hole || c.points.is_empty() {
            continue;
        }
        let bbox = bounding_box(&c.points);
        if bbox.width < min_width || bbox.height < min_height {
            continue;
        }
        let pts: Vec<(f64, f64)> = c.points.iter().map(|&(x, y)| (x as f64, y as f64)).collect();
        let polygon = rdp_simplify(&pts, simplify_epsilon)
            .into_iter()
            .map(|(x, y)| Point { x: x as usize, y: y as usize })
            .collect();
        regions.push(TextRegion { polygon, bbox });
    }
    regions
}

fn bounding_box(points: &[(usize, usize)]) -> Rect {
    let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0usize, 0usize);
    for &(x, y) in points {
        x0 = x0.min(x);
        y0 = y0.min(y);
        x1 = x1.max(x);
        y1 = y1.max(y);
    }
    Rect::new(x0, y0, x1 - x0 + 1, y1 - y0 + 1)
}

/// Fills background runs of length `<= gap` that lie between two foreground pixels in a row.
fn close_rows(mask: &mut [u8], w: usize, h: usize, gap: usize) {
    if gap == 0 {
        return;
    }
    for y in 0..h {
        let row = &mut mask[y * w..(y + 1) * w];
        let mut last: Option<usize> = None;
        for x in 0..w {
            if row[x] != 0 {
                if let Some(p) = last {
                    let run = x - p - 1;
                    if run > 0 && run <= gap {
                        row[p + 1..x].iter_mut().for_each(|v| *v = 1);
                    }
                }
                last = Some(x);
            }
        }
    }
}

/// Column-wise counterpart of [`close_rows`].
fn close_cols(mask: &mut [u8], w: usize, h: usize, gap: usize) {
    if gap == 0 {
        return;
    }
    for x in 0..w {
        let mut last: Option<usize> = None;
        for y in 0..h {
            if mask[y * w + x] != 0 {
                if let Some(p) = last {
                    let run = y - p - 1;
                    if run > 0 && run <= gap {
                        for yy in p + 1..y {
                            mask[yy * w + x] = 1;
                        }
                    }
                }
                last = Some(y);
            }
        }
    }
}

/// Ramer–Douglas–Peucker simplification (Ramer 1972; Douglas & Peucker 1973).
///
/// Keeps the first and last points. Returns the simplified polyline.
pub fn rdp_simplify(points: &[(f64, f64)], epsilon: f64) -> Vec<(f64, f64)> {
    let n = points.len();
    if n < 3 {
        return points.to_vec();
    }
    let mut keep = vec![false; n];
    keep[0] = true;
    keep[n - 1] = true;
    let mut stack = vec![(0usize, n - 1)];
    while let Some((a, b)) = stack.pop() {
        if b <= a + 1 {
            continue;
        }
        let (mut best_i, mut best_d) = (a, -1.0f64);
        for i in a + 1..b {
            let d = perp_distance(points[i], points[a], points[b]);
            if d > best_d {
                best_d = d;
                best_i = i;
            }
        }
        if best_d > epsilon {
            keep[best_i] = true;
            stack.push((a, best_i));
            stack.push((best_i, b));
        }
    }
    points
        .iter()
        .zip(keep)
        .filter_map(|(&p, k)| if k { Some(p) } else { None })
        .collect()
}

fn perp_distance(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let len = libm::sqrt(dx * dx + dy * dy);
    if len == 0.0 {
        let (ex, ey) = (p.0 - a.0, p.1 - a.1);
        return libm::sqrt(ex * ex + ey * ey);
    }
    libm::fabs(dy * (p.0 - a.0) - dx * (p.1 - a.1)) / len
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::OcrImage;
    use alloc::vec;

    /// Builds a 1-channel image from an ASCII drawing. `#` is ink, `.` is paper.
    fn image_from(rows: &[&str]) -> (usize, usize, Vec<u8>) {
        let h = rows.len();
        let w = rows.iter().map(|r| r.len()).max().unwrap_or(0);
        let data = rows
            .iter()
            .flat_map(|r| {
                r.bytes()
                    .chain(core::iter::repeat(b'.'))
                    .take(w)
                    .map(|c| if c == b'#' { 0u8 } else { 255u8 })
            })
            .collect();
        (w, h, data)
    }

    #[test]
    fn characters_closed_into_one_word() {
        // Three glyphs separated by 2 px gaps merge into one region.
        let (w, h, data) = image_from(&[
            "..............................",
            "..##..##..##.................",
            "..##..##..##.................",
            "..##..##..##.................",
            "..............................",
        ]);
        let img = OcrImage::new(&data, w, h, w, 1).unwrap();
        let det = ClassicalDetector { min_width: 1, min_height: 1, ..Default::default() };
        let regions = det.detect(&img).unwrap();
        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0].bbox, Rect::new(2, 1, 10, 3));
    }

    #[test]
    fn distant_words_stay_separate() {
        let (w, h, data) = image_from(&[
            "...........................................",
            "..###.....................................",
            "..###.....................................",
            "..###..................###................",
            "..###..................###................",
            "...........................................",
        ]);
        let img = OcrImage::new(&data, w, h, w, 1).unwrap();
        let det = ClassicalDetector { min_width: 1, min_height: 1, ..Default::default() };
        let regions = det.detect(&img).unwrap();
        assert_eq!(regions.len(), 2);
    }

    #[test]
    fn ring_yields_single_region() {
        let (w, h, data) = image_from(&[
            "#######",
            "#.....#",
            "#.....#",
            "#######",
        ]);
        let img = OcrImage::new(&data, w, h, w, 1).unwrap();
        let regions = ClassicalDetector { min_height: 1, min_width: 1, ..Default::default() }
            .detect(&img)
            .unwrap();
        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0].bbox, Rect::new(0, 0, 7, 4));
    }

    #[test]
    fn rdp_keeps_corners_of_an_l_shape() {
        let pts = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (2.0, 1.0), (2.0, 2.0)];
        let out = rdp_simplify(&pts, 0.1);
        assert_eq!(out, vec![(0.0, 0.0), (2.0, 0.0), (2.0, 2.0)]);
    }

    #[test]
    fn rejects_colour_input() {
        let data = vec![0u8; 12];
        let img = OcrImage::new(&data, 2, 2, 6, 3).unwrap();
        assert_eq!(
            ClassicalDetector::default().detect(&img),
            Err(OcrError::InvalidChannels(3))
        );
    }
}
