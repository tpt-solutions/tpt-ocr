// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-copy image views.
//!
//! [`OcrImage`] borrows pixel memory and describes it with a row stride, so
//! sub-regions are slices of the parent buffer. Cropping never allocates.
//! [`OcrImageOwned`] owns a packed buffer and hands out views of it.

use alloc::vec::Vec;

use crate::error::OcrError;

fn validate(len: usize, width: usize, height: usize, stride: usize, channels: u8) -> Result<(), OcrError> {
    if width == 0 || height == 0 || !(1..=4).contains(&channels) {
        return Err(if (1..=4).contains(&channels) {
            OcrError::InvalidDimensions
        } else {
            OcrError::InvalidChannels(channels)
        });
    }
    let row_bytes = width
        .checked_mul(channels as usize)
        .ok_or(OcrError::InvalidDimensions)?;
    if stride < row_bytes {
        return Err(OcrError::InvalidDimensions);
    }
    let required = (height - 1)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(row_bytes))
        .ok_or(OcrError::InvalidDimensions)?;
    if len < required {
        return Err(OcrError::BufferTooSmall { required, actual: len });
    }
    Ok(())
}

/// A zero-copy, strided view of 8-bit image data.
///
/// Pixels are interleaved: channel `c` of pixel `(x, y)` is at
/// `y * stride + x * channels + c`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OcrImage<'a> {
    data: &'a [u8],
    width: usize,
    height: usize,
    stride: usize,
    channels: u8,
}

impl<'a> OcrImage<'a> {
    /// Wraps an existing buffer.
    ///
    /// `stride` is the byte distance between row starts. It must be at least
    /// `width * channels`. The buffer must hold the last row in full.
    pub fn new(
        data: &'a [u8],
        width: usize,
        height: usize,
        stride: usize,
        channels: u8,
    ) -> Result<Self, OcrError> {
        validate(data.len(), width, height, stride, channels)?;
        Ok(Self { data, width, height, stride, channels })
    }

    /// Width in pixels.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Height in pixels.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Byte distance between row starts.
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Channels per pixel.
    pub fn channels(&self) -> u8 {
        self.channels
    }

    /// Returns row `y` as `width * channels` bytes, or `None` if out of range.
    pub fn row(&self, y: usize) -> Option<&'a [u8]> {
        if y >= self.height {
            return None;
        }
        let data: &'a [u8] = self.data;
        let start = y * self.stride;
        Some(&data[start..start + self.width * self.channels as usize])
    }

    /// Returns the channel bytes of pixel `(x, y)`, or `None` if out of range.
    pub fn pixel(&self, x: usize, y: usize) -> Option<&'a [u8]> {
        if x >= self.width {
            return None;
        }
        let ch = self.channels as usize;
        let row = self.row(y)?;
        Some(&row[x * ch..x * ch + ch])
    }

    /// Returns a zero-copy view of the rectangle at `(x, y)` with the given size.
    ///
    /// Performs no allocation. The returned view borrows the same memory.
    pub fn sub_image(&self, x: usize, y: usize, width: usize, height: usize) -> Result<OcrImage<'a>, OcrError> {
        if width == 0 || height == 0 {
            return Err(OcrError::InvalidDimensions);
        }
        let x_end = x.checked_add(width).ok_or(OcrError::OutOfBounds)?;
        let y_end = y.checked_add(height).ok_or(OcrError::OutOfBounds)?;
        if x_end > self.width || y_end > self.height {
            return Err(OcrError::OutOfBounds);
        }
        let ch = self.channels as usize;
        let data: &'a [u8] = self.data;
        let offset = y * self.stride + x * ch;
        let len = (height - 1) * self.stride + width * ch;
        Ok(OcrImage {
            data: &data[offset..offset + len],
            width,
            height,
            stride: self.stride,
            channels: self.channels,
        })
    }
}

/// An owned, packed image buffer (stride equals `width * channels`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OcrImageOwned {
    data: Vec<u8>,
    width: usize,
    height: usize,
    channels: u8,
}

impl OcrImageOwned {
    /// Takes ownership of a packed buffer of `width * height * channels` bytes.
    pub fn new(data: Vec<u8>, width: usize, height: usize, channels: u8) -> Result<Self, OcrError> {
        let stride = width.checked_mul(channels as usize).ok_or(OcrError::InvalidDimensions)?;
        validate(data.len(), width, height, stride, channels)?;
        Ok(Self { data, width, height, channels })
    }

    /// Crate-internal constructor for buffers whose length is already known to be correct.
    pub(crate) fn from_parts(data: Vec<u8>, width: usize, height: usize, channels: u8) -> Self {
        debug_assert_eq!(data.len(), width * height * channels as usize);
        Self { data, width, height, channels }
    }

    /// Width in pixels.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Height in pixels.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Channels per pixel.
    pub fn channels(&self) -> u8 {
        self.channels
    }

    /// Borrows the buffer as a zero-copy view.
    pub fn view(&self) -> OcrImage<'_> {
        OcrImage {
            data: &self.data,
            width: self.width,
            height: self.height,
            stride: self.width * self.channels as usize,
            channels: self.channels,
        }
    }

    /// Returns the packed pixel bytes.
    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }

    /// Consumes the image and returns its buffer.
    pub fn into_vec(self) -> Vec<u8> {
        self.data
    }
}

#[cfg(feature = "std")]
impl OcrImageOwned {
    /// Loads a PNG or JPEG file. Grey images keep one channel; others become RGB.
    pub fn from_file<P: AsRef<std::path::Path>>(path: P) -> Result<Self, OcrError> {
        let img = ::image::open(path).map_err(|e| OcrError::Io(alloc::format!("{e}")))?;
        Self::from_dynamic(img)
    }

    /// Decodes a PNG or JPEG held in memory. Same channel rules as [`from_file`](Self::from_file).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, OcrError> {
        let img = ::image::load_from_memory(bytes).map_err(|e| OcrError::Io(alloc::format!("{e}")))?;
        Self::from_dynamic(img)
    }

    fn from_dynamic(img: ::image::DynamicImage) -> Result<Self, OcrError> {
        use ::image::ColorType;
        let (width, height) = (img.width() as usize, img.height() as usize);
        match img.color() {
            ColorType::L8 | ColorType::La8 | ColorType::L16 | ColorType::La16 => {
                let buf = img.into_luma8().into_raw();
                Self::new(buf, width, height, 1)
            }
            _ => {
                let buf = img.into_rgb8().into_raw();
                Self::new(buf, width, height, 3)
            }
        }
    }

    /// Writes the image as PNG. Supports 1 (grey), 3 (RGB) and 4 (RGBA) channels.
    pub fn save_png<P: AsRef<std::path::Path>>(&self, path: P) -> Result<(), OcrError> {
        let (w, h) = (self.width as u32, self.height as u32);
        let res = match self.channels {
            1 => ::image::GrayImage::from_raw(w, h, self.data.clone())
                .map(|b| b.save(path))
                .ok_or(OcrError::InvalidDimensions)?,
            3 => ::image::RgbImage::from_raw(w, h, self.data.clone())
                .map(|b| b.save(path))
                .ok_or(OcrError::InvalidDimensions)?,
            4 => ::image::RgbaImage::from_raw(w, h, self.data.clone())
                .map(|b| b.save(path))
                .ok_or(OcrError::InvalidDimensions)?,
            c => return Err(OcrError::InvalidChannels(c)),
        };
        res.map_err(|e| OcrError::Io(alloc::format!("{e}")))
    }
}
