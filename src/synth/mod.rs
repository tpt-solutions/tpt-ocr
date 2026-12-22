// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Synthetic text-line generator for recogniser training.
//!
//! Everything here is original: the glyphs in [`font`], the word list below
//! (ordinary English words written for this project), and the rendering code.
//! No third-party fonts, images or corpora are used.
//!
//! Lines are rendered at a fixed height of [`LINE_HEIGHT`] pixels, matching
//! the recogniser's input height.

pub mod font;

use alloc::string::String;
use alloc::vec::Vec;

use crate::image::OcrImageOwned;
use crate::preprocess::rotate_deg;
use font::{GLYPH_H, GLYPH_W};

/// Height of rendered lines, in pixels.
pub const LINE_HEIGHT: usize = 32;
/// Integer scale of the 5x7 glyphs in rendered lines.
pub const GLYPH_SCALE: usize = 4;

/// Small deterministic generator (xorshift64*). Same seed, same output.
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    /// Creates a generator. Seed 0 is remapped so the state is never zero.
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    /// Next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform integer in `[0, n)`. Returns 0 when `n` is 0.
    pub fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next_u64() % n as u64) as usize
        }
    }

    /// Uniform integer in `[lo, hi]` (inclusive).
    pub fn range(&mut self, lo: i32, hi: i32) -> i32 {
        lo + self.below((hi - lo + 1).max(1) as usize) as i32
    }

    /// Uniform float in `[0, 1)`.
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Words used to build training text. Common English words, written for this project.
pub const WORDS: &[&str] = &[
    "the", "of", "and", "to", "in", "is", "you", "that", "it", "he", "was", "for", "on", "are",
    "as", "with", "his", "they", "at", "be", "this", "have", "from", "or", "one", "had", "by",
    "word", "but", "not", "what", "all", "were", "we", "when", "your", "can", "said", "there",
    "use", "an", "each", "which", "she", "do", "how", "their", "if", "will", "up", "other",
    "about", "out", "many", "then", "them", "these", "so", "some", "her", "would", "make",
    "like", "him", "into", "time", "has", "look", "two", "more", "write", "go", "see", "number",
    "no", "way", "could", "people", "my", "than", "first", "water", "been", "call", "who", "oil",
    "its", "now", "find", "long", "down", "day", "did", "get", "come", "made", "may", "part",
    "over", "new", "sound", "take", "only", "little", "work", "know", "place", "year", "live",
    "me", "back", "give", "most", "very", "after", "thing", "our", "just", "name", "good",
    "sentence", "man", "think", "say", "great", "where", "help", "through", "much", "before",
    "line", "right", "too", "mean", "old", "any", "same", "tell", "boy", "follow", "came",
    "want", "show", "also", "around", "form", "three", "small", "set", "put", "end", "does",
    "another", "well", "large", "must", "big", "even", "such", "because", "turn", "here",
    "why", "ask", "went", "men", "read", "need", "land", "different", "home", "us", "move",
    "try", "kind", "hand", "picture", "again", "change", "off", "play", "spell", "air",
    "quick", "brown", "fox", "jumps", "lazy", "dog", "invoice", "total", "receipt", "date",
    "address", "street", "city", "country", "scan", "page", "document", "table", "column",
    "report", "summary", "amount", "payment", "account", "balance", "customer", "order",
];

/// Characters used in random non-word tokens.
const TOKEN_CHARS: &[u8] =
    b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,;:!?'\"-()/&@#$%*+=";

/// Builds a random line of text: mostly words, some numbers, some mixed tokens.
pub fn sample_text(rng: &mut Rng) -> String {
    let parts = 1 + rng.below(3);
    let mut out = String::new();
    for i in 0..parts {
        if i > 0 {
            out.push(' ');
        }
        let kind = rng.below(100);
        if kind < 70 {
            out.push_str(WORDS[rng.below(WORDS.len())]);
        } else if kind < 85 {
            let len = 1 + rng.below(6);
            for _ in 0..len {
                out.push((b'0' + rng.below(10) as u8) as char);
            }
        } else {
            let len = 2 + rng.below(5);
            for _ in 0..len {
                out.push(TOKEN_CHARS[rng.below(TOKEN_CHARS.len())] as char);
            }
        }
    }
    out
}

/// Like [`sample_text`], but about half of the parts are random tokens, not words.
/// Used for the recogniser's random-token training data, where the baseline model is weakest.
pub fn sample_text_tokens(rng: &mut Rng) -> String {
    let parts = 2 + rng.below(3);
    let mut out = String::new();
    for i in 0..parts {
        if i > 0 {
            out.push(' ');
        }
        if rng.below(100) < 50 {
            out.push_str(WORDS[rng.below(WORDS.len())]);
        } else {
            let len = 2 + rng.below(6);
            for _ in 0..len {
                out.push(TOKEN_CHARS[rng.below(TOKEN_CHARS.len())] as char);
            }
        }
    }
    out
}

/// Renders `text` as a grey line image of height [`LINE_HEIGHT`].
///
/// Dark ink on a light, slightly uneven background. The line is randomly
/// skewed by up to ±3 degrees, with noise and a random inter-glyph gap.
/// Returns `None` if the text has no characters the font covers, or the
/// result would be empty.
pub fn render_line(text: &str, rng: &mut Rng) -> Option<OcrImageOwned> {
    render_line_at(text, GLYPH_SCALE, LINE_HEIGHT, rng)
}

/// Like [`render_line`], with glyph scale `scale` (pixels per cell) and a line
/// of height `height` (at least `GLYPH_H * scale`).
pub fn render_line_at(text: &str, scale: usize, height: usize, rng: &mut Rng) -> Option<OcrImageOwned> {
    if scale == 0 || height < GLYPH_H * scale {
        return None;
    }
    // 1. Ink mask at glyph resolution, 0 = paper, 255 = ink, arranged on a
    //    canvas of 7 glyph rows. The text is scaled up afterwards.
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return None;
    }
    let gap = 1 + rng.below(2); // cells between glyphs
    let cells_w = chars.len() * (GLYPH_W + gap) - gap;
    let mut cells = alloc::vec![false; cells_w * GLYPH_H];
    let mut x0 = 0usize;
    for &c in &chars {
        if let Some(rows) = font::glyph(c) {
            for (y, row) in rows.iter().enumerate() {
                for (x, b) in row.bytes().enumerate() {
                    if b == b'#' {
                        cells[y * cells_w + x0 + x] = true;
                    }
                }
            }
        }
        x0 += GLYPH_W + gap;
    }

    // 2. Scale the cells, then centre them vertically in the line height.
    let scaled_w = cells_w * scale;
    let scaled_h = GLYPH_H * scale;
    let pad_x = 6 + rng.below(12);
    let canvas_w = scaled_w + 2 * pad_x;
    let pad_y = (height - scaled_h) / 2;

    // Mask follows the binarised convention: ink 0, paper 255. This lets
    // rotate_deg fill exposed corners with paper.
    let mut mask = alloc::vec![255u8; canvas_w * height];
    for y in 0..scaled_h {
        for x in 0..scaled_w {
            if cells[(y / scale) * cells_w + x / scale] {
                mask[(pad_y + y) * canvas_w + pad_x + x] = 0;
            }
        }
    }
    let mask_img = OcrImageOwned::new(mask, canvas_w, height, 1).ok()?;

    // 3. Skew. Rotation is about the centre and keeps the canvas size.
    let angle = rng.unit() * 6.0 - 3.0;
    let skewed = rotate_deg(&mask_img.view(), angle);

    // 4. Grey levels: uneven paper brightness, dark ink, mild noise.
    let ink_level = rng.range(0, 90);
    let paper_top = rng.range(190, 250);
    let slope = rng.range(0, 40);
    let noise_amp = rng.range(0, 14);
    let mut out = Vec::with_capacity(canvas_w * height);
    let src = skewed.as_bytes();
    for y in 0..height {
        for x in 0..canvas_w {
            let base = if src[y * canvas_w + x] == 0 {
                ink_level
            } else {
                paper_top - slope * x as i32 / canvas_w as i32
            };
            let noise = if noise_amp > 0 { rng.range(-noise_amp, noise_amp) } else { 0 };
            out.push((base + noise).clamp(0, 255) as u8);
        }
    }
    OcrImageOwned::new(out, canvas_w, height, 1).ok()
}

/// Ground truth for a generated page: the bounding box of each line's ink.
pub type PageBoxes = Vec<crate::types::Rect>;

/// Renders a `w` x `h` page of random text lines at random scales, with at
/// least `GAP` pixels between lines. Returns the grey page (ink dark, paper
/// light) and the ink bounding box of each line.
pub fn render_page(w: usize, h: usize, rng: &mut Rng) -> (OcrImageOwned, PageBoxes) {
    const GAP: usize = 8;
    let mut page = alloc::vec![0u8; w * h];
    for (i, px) in page.iter_mut().enumerate() {
        // Paper with a gentle left-to-right gradient.
        let x = i % w;
        *px = (225 + (x * 20 / w.max(1))) as u8;
    }
    let mut boxes: PageBoxes = Vec::new();
    let target = 1 + rng.below(6);
    let mut attempts = 0;
    while boxes.len() < target && attempts < 60 {
        attempts += 1;
        let text = sample_text(rng);
        let scale = 2 + rng.below(3);
        let height = GLYPH_H * scale + 4;
        let Some(line) = render_line_at(&text, scale, height, rng) else { continue };
        let (lw, lh) = (line.width(), line.height());
        if lw > w || lh > h {
            continue;
        }
        let x0 = rng.below(w - lw + 1);
        let y0 = rng.below(h - lh + 1);
        // Reject positions that come within GAP of an existing line.
        let clash = boxes.iter().any(|b: &crate::types::Rect| {
            x0 < b.right() + GAP
                && b.x < x0 + lw + GAP
                && y0 < b.bottom() + GAP
                && b.y < y0 + lh + GAP
        });
        if clash {
            continue;
        }
        // Copy the line into the page, and measure its ink.
        let (mut ix0, mut iy0, mut ix1, mut iy1) = (usize::MAX, usize::MAX, 0usize, 0usize);
        let src = line.as_bytes();
        for y in 0..lh {
            for x in 0..lw {
                let v = src[y * lw + x];
                page[(y0 + y) * w + x0 + x] = v;
                if v < 128 {
                    ix0 = ix0.min(x);
                    iy0 = iy0.min(y);
                    ix1 = ix1.max(x);
                    iy1 = iy1.max(y);
                }
            }
        }
        if ix0 == usize::MAX {
            continue;
        }
        boxes.push(crate::types::Rect::new(x0 + ix0, y0 + iy0, ix1 - ix0 + 1, iy1 - iy0 + 1));
    }
    let img = OcrImageOwned::new(page, w, h, 1).expect("page buffer matches its size");
    (img, boxes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_is_deterministic() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
        assert_ne!(Rng::new(1).next_u64(), Rng::new(2).next_u64());
    }

    #[test]
    fn rng_ranges_hold() {
        let mut r = Rng::new(7);
        for _ in 0..1000 {
            let v = r.range(-3, 3);
            assert!((-3..=3).contains(&v));
            let u = r.unit();
            assert!((0.0..1.0).contains(&u));
        }
    }

    #[test]
    fn sample_text_uses_supported_characters() {
        let mut r = Rng::new(3);
        for _ in 0..200 {
            let s = sample_text(&mut r);
            assert!(!s.is_empty());
            assert!(s.chars().all(|c| font::glyph(c).is_some()), "unsupported char in {s:?}");
        }
    }

    #[test]
    fn sample_text_tokens_uses_supported_characters_and_more_tokens() {
        let mut r = Rng::new(4);
        let mut with_token = 0;
        for _ in 0..200 {
            let s = sample_text_tokens(&mut r);
            assert!(!s.is_empty());
            assert!(s.chars().all(|c| font::glyph(c).is_some()), "unsupported char in {s:?}");
            if s.split(' ').any(|part| !WORDS.contains(&part)) {
                with_token += 1;
            }
        }
        // Each part is a token with probability 1/2, so almost every line has one.
        assert!(with_token > 150, "only {with_token} of 200 lines had a token");
    }

    #[test]
    fn rendered_line_has_fixed_height_and_ink() {
        let mut r = Rng::new(11);
        let img = render_line("Hello 2026", &mut r).unwrap();
        assert_eq!(img.height(), LINE_HEIGHT);
        assert_eq!(img.channels(), 1);
        assert!(img.width() > 10 * GLYPH_SCALE);
        // The ink must be darker than the paper somewhere.
        let min = img.as_bytes().iter().copied().min().unwrap();
        let max = img.as_bytes().iter().copied().max().unwrap();
        assert!(max as i32 - min as i32 > 100, "min {min} max {max}");
    }

    #[test]
    fn rendering_is_deterministic_per_seed() {
        let a = render_line("abc", &mut Rng::new(5)).unwrap();
        let b = render_line("abc", &mut Rng::new(5)).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn page_boxes_lie_inside_and_do_not_overlap() {
        let mut r = Rng::new(9);
        for _ in 0..20 {
            let (img, boxes) = render_page(320, 320, &mut r);
            assert_eq!((img.width(), img.height()), (320, 320));
            for (i, a) in boxes.iter().enumerate() {
                assert!(a.right() <= 320 && a.bottom() <= 320);
                for b in &boxes[i + 1..] {
                    let apart = a.right() + 8 <= b.x || b.right() + 8 <= a.x
                        || a.bottom() + 8 <= b.y || b.bottom() + 8 <= a.y;
                    assert!(apart, "{a:?} and {b:?} too close");
                }
            }
        }
    }

    #[test]
    fn empty_text_renders_nothing() {
        assert!(render_line("", &mut Rng::new(1)).is_none());
    }
}
