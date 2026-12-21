// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Dense `f32` tensors and the inference backend abstraction.

use alloc::vec::Vec;

use crate::error::OcrError;

/// A dense, row-major `f32` tensor.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    shape: Vec<usize>,
    data: Vec<f32>,
}

impl Tensor {
    /// Creates a tensor. The product of `shape` must equal `data.len()`.
    pub fn new(shape: Vec<usize>, data: Vec<f32>) -> Result<Self, OcrError> {
        let mut expected: usize = 1;
        for &d in &shape {
            expected = expected.checked_mul(d).ok_or(OcrError::InvalidTensorShape)?;
        }
        if expected != data.len() {
            return Err(OcrError::InvalidTensorShape);
        }
        Ok(Self { shape, data })
    }

    /// The dimensions.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The elements in row-major order.
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// Consumes the tensor and returns its elements.
    pub fn into_data(self) -> Vec<f32> {
        self.data
    }
}

/// Runs a model. Implementations live behind feature flags (for example `TractBackend`).
pub trait TensorBackend {
    /// Loads a serialized model.
    fn load_model(&mut self, model_bytes: &[u8]) -> Result<(), OcrError>;
    /// Runs the loaded model on `input`.
    fn run_inference(&self, input: &Tensor) -> Result<Tensor, OcrError>;
}
