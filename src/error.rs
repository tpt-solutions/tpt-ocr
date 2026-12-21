// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Error type shared by every pipeline stage.

use core::fmt;

/// Errors produced by the OCR pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OcrError {
    /// Width, height, or stride is zero or inconsistent.
    InvalidDimensions,
    /// The channel count is not supported by the operation.
    InvalidChannels(u8),
    /// The backing buffer is smaller than the layout requires.
    BufferTooSmall {
        /// Bytes required by the layout.
        required: usize,
        /// Bytes actually supplied.
        actual: usize,
    },
    /// A rectangle lies outside the image.
    OutOfBounds,
    /// A tensor's shape does not match its data length.
    InvalidTensorShape,
    /// The engine was built with a missing or inconsistent component.
    Config(&'static str),
    /// An inference backend failed.
    Backend(&'static str),
    /// An image file could not be read or written (requires `std`).
    #[cfg(feature = "std")]
    Io(alloc::string::String),
}

impl fmt::Display for OcrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OcrError::InvalidDimensions => write!(f, "invalid image dimensions or stride"),
            OcrError::InvalidChannels(c) => write!(f, "unsupported channel count: {c}"),
            OcrError::BufferTooSmall { required, actual } => {
                write!(f, "buffer too small: need {required} bytes, have {actual}")
            }
            OcrError::OutOfBounds => write!(f, "region lies outside the image"),
            OcrError::InvalidTensorShape => write!(f, "tensor shape does not match data length"),
            OcrError::Config(msg) => write!(f, "invalid engine configuration: {msg}"),
            OcrError::Backend(msg) => write!(f, "inference backend error: {msg}"),
            #[cfg(feature = "std")]
            OcrError::Io(msg) => write!(f, "image I/O error: {msg}"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for OcrError {}
