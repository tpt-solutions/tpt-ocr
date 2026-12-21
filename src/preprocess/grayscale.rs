// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Grayscale conversion with integer luma (ITU-R BT.601 weights, scaled by 256).

use alloc::vec::Vec;

use crate::image::{OcrImage, OcrImageOwned};

/// Integer luma: `(77 R + 150 G + 29 B) / 256`, rounded.
#[inline]
pub fn luma(r: u8, g: u8, b: u8) -> u8 {
    ((77u32 * r as u32 + 150 * g as u32 + 29 * b as u32 + 128) >> 8) as u8
}

/// Converts any 1–4 channel image to one channel.
///
/// One and two channel inputs take their first channel. Three and four channel
/// inputs use [`luma`]. Alpha is ignored.
pub fn to_gray(img: &OcrImage) -> OcrImageOwned {
    let (w, h) = (img.width(), img.height());
    let ch = img.channels() as usize;
    let mut out: Vec<u8> = Vec::with_capacity(w * h);
    for y in 0..h {
        let row = img.row(y).expect("row index is within height");
        if ch <= 2 {
            out.extend(row.chunks_exact(ch).map(|px| px[0]));
        } else {
            out.extend(row.chunks_exact(ch).map(|px| luma(px[0], px[1], px[2])));
        }
    }
    OcrImageOwned::from_parts(out, w, h, 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn white_and_black_map_to_extremes() {
        assert_eq!(luma(255, 255, 255), 255);
        assert_eq!(luma(0, 0, 0), 0);
    }

    #[test]
    fn rgb_to_gray_matches_weights() {
        // Pure green is weighted most heavily.
        let data = vec![0, 255, 0];
        let img = OcrImage::new(&data, 1, 1, 3, 3).unwrap();
        let g = to_gray(&img);
        // 150 / 256 * 255 = 149.4, which rounds to 149.
        assert_eq!(g.as_bytes(), &[149]);
    }

    #[test]
    fn respects_stride_padding() {
        // 2x2 RGB with 2 bytes of padding per row (stride 8).
        let data = vec![
            255, 255, 255, 0, 0, 0, 9, 9,
            0, 0, 0, 255, 255, 255, 9, 9,
        ];
        let img = OcrImage::new(&data, 2, 2, 8, 3).unwrap();
        let g = to_gray(&img);
        assert_eq!(g.as_bytes(), &[255, 0, 0, 255]);
    }
}
