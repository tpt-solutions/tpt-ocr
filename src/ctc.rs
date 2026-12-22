// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Greedy CTC decoding (Graves et al., 2006).
//!
//! Each time step takes its most probable class. Repeated classes merge, and
//! blanks are dropped. Confidence is the mean softmax probability of the
//! classes that were emitted.

use alloc::vec::Vec;

use crate::error::OcrError;
use crate::tensor::Tensor;

/// Result of greedy CTC decoding.
#[derive(Debug, Clone, PartialEq)]
pub struct CtcOutput {
    /// Emitted class indices, in order.
    pub labels: Vec<usize>,
    /// Mean probability of the emitted classes, in `[0, 1]`. Zero if nothing was emitted.
    pub confidence: f32,
}

/// Decodes `[time, classes]` logits (a `[1, time, classes]` tensor also works).
pub fn greedy_decode(logits: &Tensor, blank: usize) -> Result<CtcOutput, OcrError> {
    greedy_decode_biased(logits, blank, None)
}

/// Like [`greedy_decode`], but adds `bias` to one class's logit before choosing the best
/// class. `bias` is `(class, amount)`. A positive amount makes that class easier to emit,
/// which helps a class the model under-produces, such as the space between words. The
/// confidence is still the softmax probability of the chosen class, without the bias.
pub fn greedy_decode_biased(
    logits: &Tensor,
    blank: usize,
    bias: Option<(usize, f32)>,
) -> Result<CtcOutput, OcrError> {
    let shape = logits.shape();
    let classes = *shape.last().ok_or(OcrError::InvalidTensorShape)?;
    if classes == 0 || blank >= classes {
        return Err(OcrError::InvalidTensorShape);
    }
    let steps = logits.data().len() / classes;
    let data = logits.data();

    let mut labels = Vec::new();
    let mut probs = Vec::new();
    let mut prev = usize::MAX;

    for t in 0..steps {
        let row = &data[t * classes..(t + 1) * classes];
        let (best, _) = row
            .iter()
            .copied()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, v)| {
                let v = match bias {
                    Some((class, amount)) if class == i => v + amount,
                    _ => v,
                };
                if v > bv { (i, v) } else { (bi, bv) }
            });
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if best != blank && best != prev {
            let sum: f32 = row.iter().map(|&v| libm::expf(v - max)).sum();
            probs.push(1.0 / sum);
            labels.push(best);
        }
        prev = best;
    }

    let confidence = if probs.is_empty() {
        0.0
    } else {
        probs.iter().sum::<f32>() / probs.len() as f32
    };
    Ok(CtcOutput { labels, confidence })
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn logits(steps: &[usize], classes: usize) -> Tensor {
        let mut data = vec![0.0f32; steps.len() * classes];
        for (t, &c) in steps.iter().enumerate() {
            data[t * classes + c] = 10.0;
        }
        Tensor::new(vec![steps.len(), classes], data).unwrap()
    }

    #[test]
    fn collapses_repeats_and_drops_blanks() {
        // blank = 0. Sequence: 1 1 _ 2 2 _ 3  ->  1 2 3
        let t = logits(&[1, 1, 0, 2, 2, 0, 3], 4);
        let out = greedy_decode(&t, 0).unwrap();
        assert_eq!(out.labels, vec![1, 2, 3]);
        assert!(out.confidence > 0.99);
    }

    #[test]
    fn blank_separates_repeated_labels() {
        let t = logits(&[1, 0, 1], 3);
        assert_eq!(greedy_decode(&t, 0).unwrap().labels, vec![1, 1]);
    }

    #[test]
    fn bias_makes_a_close_class_win() {
        // Class 2 narrowly beats class 1 at the only step. A bias on class 1 flips the choice.
        let t = Tensor::new(vec![1, 3], vec![0.0, 1.0, 1.2]).unwrap();
        assert_eq!(greedy_decode(&t, 0).unwrap().labels, vec![2]);
        assert_eq!(greedy_decode_biased(&t, 0, Some((1, 0.5))).unwrap().labels, vec![1]);
    }

    #[test]
    fn all_blank_gives_empty_output() {
        let t = logits(&[0, 0, 0], 2);
        let out = greedy_decode(&t, 0).unwrap();
        assert!(out.labels.is_empty());
        assert_eq!(out.confidence, 0.0);
    }

    #[test]
    fn rejects_bad_blank_index() {
        let t = logits(&[1], 2);
        assert_eq!(greedy_decode(&t, 5), Err(OcrError::InvalidTensorShape));
    }
}
