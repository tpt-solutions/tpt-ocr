// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Stage 4: reading order and text cleanup.

use alloc::string::String;
use alloc::vec::Vec;

use unicode_normalization::UnicodeNormalization;

use crate::error::OcrError;
use crate::layout::reading_order;
use crate::traits::PostProcessor;
use crate::types::{Document, Line};

/// Orders lines with XY-cut, normalises text to NFC, collapses whitespace,
/// and drops lines that end up empty.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DefaultPostprocessor;

impl DefaultPostprocessor {
    /// Creates the default post-processor.
    pub fn new() -> Self {
        Self
    }
}

/// NFC-normalises `text`, collapses runs of whitespace to one space, and trims.
pub fn clean_text(text: &str) -> String {
    let normalised: String = text.nfc().collect();
    let mut out = String::with_capacity(normalised.len());
    for word in normalised.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(word);
    }
    out
}

impl PostProcessor for DefaultPostprocessor {
    fn process(&self, lines: Vec<Line>) -> Result<Document, OcrError> {
        let boxes: Vec<_> = lines.iter().map(|l| l.bbox).collect();
        let order = reading_order(&boxes);

        let mut slots: Vec<Option<Line>> = lines.into_iter().map(Some).collect();
        let mut ordered = Vec::with_capacity(slots.len());
        for i in order {
            if let Some(mut line) = slots[i].take() {
                line.text = clean_text(&line.text);
                if !line.text.is_empty() {
                    ordered.push(line);
                }
            }
        }
        Ok(Document::new(ordered))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collapses_whitespace_and_trims() {
        assert_eq!(clean_text("  hello \t  world \n"), "hello world");
    }

    #[test]
    fn normalises_to_nfc() {
        // "e" followed by combining acute accent becomes precomposed "é".
        assert_eq!(clean_text("cafe\u{0301}"), "caf\u{00e9}");
    }
}
