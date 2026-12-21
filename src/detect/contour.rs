// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Topological border following for binary images.
//!
//! Implements Suzuki & Abe, "Topological structural analysis of digitized
//! binary images by border following", Computer Vision, Graphics and Image
//! Processing 30(1), 1985. Foreground is 8-connected. Every outer border and
//! hole border is traced exactly once. The hierarchy (parent/child links) from
//! the paper is not computed here. Callers get a flat list, tagged as hole or outer.

use alloc::vec;
use alloc::vec::Vec;

/// A traced border.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Contour {
    /// Border pixels as `(x, y)`, in trace order.
    pub points: Vec<(usize, usize)>,
    /// `true` for a hole border (boundary of a background region), `false` for an outer border.
    pub is_hole: bool,
}

/// Neighbour offsets as `(dy, dx)`, clockwise on screen (y grows downward), starting east.
const DIRS: [(isize, isize); 8] = [
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
    (-1, 0),
    (-1, 1),
];

/// Traces all borders of a binary mask (non-zero is foreground).
///
/// `mask` must hold `width * height` bytes, row-major.
pub fn find_contours(width: usize, height: usize, mask: &[u8]) -> Vec<Contour> {
    assert_eq!(mask.len(), width * height, "mask size must match dimensions");
    if width == 0 || height == 0 {
        return Vec::new();
    }
    // Zero-padded working array. Pixel (x, y) lives at (y + 1) * pw + (x + 1).
    let pw = width + 2;
    let ph = height + 2;
    let mut f = vec![0i32; pw * ph];
    for y in 0..height {
        for x in 0..width {
            if mask[y * width + x] != 0 {
                f[(y + 1) * pw + x + 1] = 1;
            }
        }
    }
    let offs: [isize; 8] = DIRS.map(|(dy, dx)| dy * pw as isize + dx);

    let mut nbd = 1i32;
    let mut out = Vec::new();
    let mut buf = Vec::new();
    let budget = 8 * pw * ph + 16;

    for i in 1..=height {
        for j in 1..=width {
            let p = i * pw + j;
            // Step 1: find a border start.
            let (start_nb, is_hole) = if f[p] == 1 && f[p - 1] == 0 {
                (p - 1, false)
            } else if f[p] >= 1 && f[p + 1] == 0 {
                (p + 1, true)
            } else {
                continue;
            };
            nbd += 1;
            buf.clear();
            trace(&mut f, &offs, p, start_nb, nbd, budget, &mut buf);
            let points = buf
                .iter()
                .map(|&q| ((q % pw) - 1, (q / pw) - 1))
                .collect();
            out.push(Contour { points, is_hole });
        }
    }
    out
}

/// Follows one border from `start`, with `i2` a neighbour of `start` that is
/// the entry point. Writes labels into `f` and records visited pixels in `out`.
fn trace(
    f: &mut [i32],
    offs: &[isize; 8],
    start: usize,
    i2_init: usize,
    nbd: i32,
    budget: usize,
    out: &mut Vec<usize>,
) {
    let index_of = |from: usize, to: usize| -> usize {
        let d = to as isize - from as isize;
        offs.iter().position(|&o| o == d).expect("neighbour offset")
    };
    let at = |p: usize, k: usize| (p as isize + offs[k]) as usize;

    // Step 2: search clockwise around `start`, beginning at the entry point.
    let k0 = index_of(start, i2_init);
    let mut first = None;
    for t in 0..8 {
        let q = at(start, (k0 + t) % 8);
        if f[q] != 0 {
            first = Some(q);
            break;
        }
    }
    let i1 = match first {
        Some(q) => q,
        None => {
            // Isolated pixel.
            f[start] = -nbd;
            out.push(start);
            return;
        }
    };

    // Step 3: follow the border.
    let mut i2 = i1;
    let mut i3 = start;
    let mut steps = 0usize;
    loop {
        steps += 1;
        if steps > budget {
            // Unreachable for valid input. Stop rather than loop forever.
            break;
        }
        // Step 3.3: search counter-clockwise around i3, starting just after i2.
        let k0 = index_of(i3, i2);
        let east = i3 + 1;
        let mut east_zero = false;
        let mut i4 = i2;
        for t in 1..=8 {
            let q = at(i3, (k0 + 8 - t) % 8);
            if f[q] != 0 {
                i4 = q;
                break;
            }
            if q == east {
                east_zero = true;
            }
        }
        // Step 3.4: label i3.
        if east_zero {
            f[i3] = -nbd;
        } else if f[i3] == 1 {
            f[i3] = nbd;
        }
        out.push(i3);
        // Step 3.5: stop when the walk returns to its starting edge.
        if i4 == start && i3 == i1 {
            break;
        }
        i2 = i3;
        i3 = i4;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mask_from(rows: &[&str]) -> (usize, usize, Vec<u8>) {
        let h = rows.len();
        let w = rows[0].len();
        let mut m = Vec::with_capacity(w * h);
        for r in rows {
            for c in r.bytes() {
                m.push(if c == b'#' { 1 } else { 0 });
            }
        }
        (w, h, m)
    }

    #[test]
    fn single_pixel_is_one_point_contour() {
        let (w, h, m) = mask_from(&["...", ".#.", "..."]);
        let c = find_contours(w, h, &m);
        assert_eq!(c.len(), 1);
        assert_eq!(c[0].points, vec![(1, 1)]);
        assert!(!c[0].is_hole);
    }

    #[test]
    fn filled_square_traces_its_perimeter() {
        let (w, h, m) = mask_from(&["#####", "#####", "#####", "#####", "#####"]);
        let c = find_contours(w, h, &m);
        assert_eq!(c.len(), 1);
        // The perimeter of a 5x5 block has 16 pixels.
        assert_eq!(c[0].points.len(), 16);
        for &(x, y) in &c[0].points {
            assert!(x == 0 || y == 0 || x == 4 || y == 4, "({x},{y}) is interior");
        }
    }

    #[test]
    fn two_blobs_give_two_outer_contours() {
        let (w, h, m) = mask_from(&["##....##", "##....##", "........"]);
        let c = find_contours(w, h, &m);
        assert_eq!(c.len(), 2);
        assert!(c.iter().all(|k| !k.is_hole));
    }

    #[test]
    fn ring_has_outer_and_hole_border() {
        let (w, h, m) = mask_from(&["#####", "#####", "##.##", "#####", "#####"]);
        let c = find_contours(w, h, &m);
        let holes: Vec<_> = c.iter().filter(|k| k.is_hole).collect();
        let outers: Vec<_> = c.iter().filter(|k| !k.is_hole).collect();
        assert_eq!(outers.len(), 1);
        assert_eq!(holes.len(), 1);
        // A 1-px hole is 4-adjacent to four foreground pixels, which form its border.
        assert_eq!(holes[0].points.len(), 4);
        for &(x, y) in &holes[0].points {
            assert_eq!(x.abs_diff(2) + y.abs_diff(2), 1, "({x},{y}) is not 4-adjacent");
        }
    }

    #[test]
    fn diagonal_connectivity_is_eight_way() {
        // Two pixels touching only at a corner form one 8-connected blob.
        let (w, h, m) = mask_from(&["#..", ".#.", "..#"]);
        let c = find_contours(w, h, &m);
        assert_eq!(c.iter().filter(|k| !k.is_hole).count(), 1);
    }
}
