// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Reading order by recursive XY-cut.
//!
//! Nagy & Seth, "Hierarchical representation of optically scanned documents",
//! ICPR 1984. The page is split at the widest-available horizontal gap
//! (top to bottom). If there is none, it is split at a vertical gap (left to
//! right). This repeats until no gap remains, and the leftover blocks are read
//! top-to-bottom, left-to-right.

use alloc::vec::Vec;

use crate::types::Rect;

#[derive(Clone, Copy)]
enum Axis {
    Horizontal,
    Vertical,
}

impl Axis {
    fn span(self, r: &Rect) -> (usize, usize) {
        match self {
            Axis::Horizontal => (r.y, r.bottom()),
            Axis::Vertical => (r.x, r.right()),
        }
    }
}

/// Returns indices of `rects` in reading order.
pub fn reading_order(rects: &[Rect]) -> Vec<usize> {
    let mut out = Vec::with_capacity(rects.len());
    order((0..rects.len()).collect(), rects, &mut out);
    out
}

fn order(idx: Vec<usize>, rects: &[Rect], out: &mut Vec<usize>) {
    if idx.len() <= 1 {
        out.extend(idx);
        return;
    }
    // Choose the valid cut (a gap no box crosses) with the widest gap.
    // Ties go to horizontal cuts.
    let (h_groups, h_gap) = split(&idx, rects, Axis::Horizontal);
    let (v_groups, v_gap) = split(&idx, rects, Axis::Vertical);
    let chosen = if h_groups.len() > 1 && (v_groups.len() <= 1 || h_gap >= v_gap) {
        Some(h_groups)
    } else if v_groups.len() > 1 {
        Some(v_groups)
    } else {
        None
    };
    match chosen {
        Some(groups) => {
            for g in groups {
                order(g, rects, out);
            }
        }
        None => {
            let mut leaf = idx;
            leaf.sort_by_key(|&i| (rects[i].y, rects[i].x));
            out.extend(leaf);
        }
    }
}

/// Groups `idx` into bands separated by gaps along `axis`, in ascending order.
/// Also returns the widest gap between adjacent bands (0 when there is one band).
fn split(idx: &[usize], rects: &[Rect], axis: Axis) -> (Vec<Vec<usize>>, usize) {
    let mut sorted = idx.to_vec();
    sorted.sort_by_key(|&i| axis.span(&rects[i]).0);

    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut current: Vec<usize> = Vec::new();
    let mut reach = 0usize;
    let mut widest = 0usize;
    for i in sorted {
        let (start, end) = axis.span(&rects[i]);
        if !current.is_empty() && start >= reach {
            widest = widest.max(start - reach);
            groups.push(core::mem::take(&mut current));
            reach = end;
        } else {
            reach = reach.max(end);
        }
        current.push(i);
    }
    if !current.is_empty() {
        groups.push(current);
    }
    (groups, widest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn single_column_reads_top_down() {
        let rects = [
            Rect::new(0, 40, 100, 10),
            Rect::new(0, 0, 100, 10),
            Rect::new(0, 20, 100, 10),
        ];
        assert_eq!(reading_order(&rects), vec![1, 2, 0]);
    }

    #[test]
    fn two_columns_read_left_column_first() {
        // Column A (x 0..100) and column B (x 150..250), three lines each.
        let rects = [
            Rect::new(150, 0, 100, 10), // 0: B1
            Rect::new(0, 20, 100, 10),  // 1: A2
            Rect::new(0, 0, 100, 10),   // 2: A1
            Rect::new(150, 20, 100, 10), // 3: B2
            Rect::new(0, 40, 100, 10),  // 4: A3
            Rect::new(150, 40, 100, 10), // 5: B3
        ];
        assert_eq!(reading_order(&rects), vec![2, 1, 4, 0, 3, 5]);
    }

    #[test]
    fn full_width_header_precedes_columns() {
        let rects = [
            Rect::new(0, 30, 100, 10),  // 0: left column line
            Rect::new(150, 30, 100, 10), // 1: right column line
            Rect::new(0, 0, 250, 10),   // 2: header spanning both columns
        ];
        assert_eq!(reading_order(&rects), vec![2, 0, 1]);
    }

    #[test]
    fn words_on_one_line_read_left_to_right() {
        let rects = [
            Rect::new(60, 0, 20, 10),
            Rect::new(0, 0, 20, 10),
            Rect::new(30, 0, 20, 10),
        ];
        assert_eq!(reading_order(&rects), vec![1, 2, 0]);
    }

    #[test]
    fn empty_input_gives_empty_order() {
        assert!(reading_order(&[]).is_empty());
    }
}
