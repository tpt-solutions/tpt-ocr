// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! NativeBackend: a pure-Rust, `no_std + alloc` inference engine.
//!
//! It runs a feed-forward graph of a small set of layers that a CRNN-style
//! recogniser needs: 2-D convolution, ReLU, max-pooling, mean over height,
//! a height-to-sequence transpose, and a linear layer applied per time step.
//! Batch size is 1.
//!
//! Models use the `TPTM` binary format (version 1), all little-endian:
//!
//! ```text
//! magic "TPTM" | u32 version | u32 layer count
//! per layer: u8 tag, u32 parameters..., weights...
//! ```
//!
//! Version 1 stores every weight as f32. Version 2 (see [`encode_model_int8`])
//! stores each weight tensor as a dtype byte, `0` for f32 or `1` for INT8. An
//! INT8 tensor is an f32 scale followed by one signed byte per weight, and each
//! weight is `q * scale`. Biases are always f32. Weights are dequantised at
//! load, so compute is still f32. Only storage is quantised.
//!
//! | tag | layer | parameters | weights |
//! |---|---|---|---|
//! | 1 | Conv2d | in_c, out_c, kh, kw, sh, sw, ph, pw | `out_c*in_c*kh*kw` (OIHW), then `out_c` bias |
//! | 2 | Relu | none | none |
//! | 3 | MaxPool2d | kh, kw, sh, sw | none |
//! | 4 | MeanOverHeight | none | none |
//! | 5 | ToSequence | none | none |
//! | 6 | Linear | in, out | `out*in` (row-major), then `out` bias |
//! | 7 | Upsample2x | none | none |
//! | 8 | Sigmoid | none | none |
//!
//! Shapes: Conv2d, Relu, MaxPool2d, Upsample2x and Sigmoid take `[1, C, H, W]`. MeanOverHeight takes
//! `[1, C, H, W]` and returns `[1, C, 1, W]`. ToSequence takes `[1, C, 1, W]`
//! and returns `[W, C]`. Linear takes `[T, in]` and returns `[T, out]`.
//!
//! This backend is slower than an optimised runtime. Use it for portable
//! deployment, for tests, and as a reference.

use alloc::vec;
use alloc::vec::Vec;

use crate::error::OcrError;
use crate::tensor::{Tensor, TensorBackend};

const MAGIC: &[u8; 4] = b"TPTM";
/// Version written by `encode_model`: all weights as f32.
const VERSION: u32 = 1;
/// Version written by `encode_model_int8`: weight tensors may be stored as INT8.
const VERSION_INT8: u32 = 2;

/// One layer of a [`NativeBackend`] graph.
#[derive(Debug, Clone, PartialEq)]
pub enum Layer {
    /// 2-D convolution with zero padding.
    Conv2d {
        /// Input channels.
        in_c: usize,
        /// Output channels.
        out_c: usize,
        /// Kernel height.
        kh: usize,
        /// Kernel width.
        kw: usize,
        /// Vertical stride.
        sh: usize,
        /// Horizontal stride.
        sw: usize,
        /// Vertical zero padding.
        ph: usize,
        /// Horizontal zero padding.
        pw: usize,
        /// Weights, OIHW order (`out_c * in_c * kh * kw`).
        weight: Vec<f32>,
        /// Bias per output channel (`out_c`).
        bias: Vec<f32>,
    },
    /// Element-wise `max(0, x)`.
    Relu,
    /// Max-pooling over `kh x kw` windows.
    MaxPool2d {
        /// Window height.
        kh: usize,
        /// Window width.
        kw: usize,
        /// Vertical stride.
        sh: usize,
        /// Horizontal stride.
        sw: usize,
    },
    /// Averages each column over the height axis.
    MeanOverHeight,
    /// Turns `[1, C, 1, W]` into the sequence `[W, C]`.
    ToSequence,
    /// Fully connected layer applied to each row of `[T, in]`.
    Linear {
        /// Input features.
        in_f: usize,
        /// Output features.
        out_f: usize,
        /// Weights, row-major `out_f x in_f`.
        weight: Vec<f32>,
        /// Bias (`out_f`).
        bias: Vec<f32>,
    },
    /// Nearest-neighbour 2x upsampling of height and width.
    Upsample2x,
    /// Element-wise logistic function.
    Sigmoid,
}

/// Pure-Rust inference backend. See the module documentation for the format.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct NativeBackend {
    layers: Vec<Layer>,
}

impl NativeBackend {
    /// Creates a backend with no model loaded.
    pub fn new() -> Self {
        Self { layers: Vec::new() }
    }

    /// Creates a backend from an in-memory layer list.
    pub fn from_layers(layers: Vec<Layer>) -> Self {
        Self { layers }
    }

    /// The loaded layers.
    pub fn layers(&self) -> &[Layer] {
        &self.layers
    }
}

impl TensorBackend for NativeBackend {
    fn load_model(&mut self, model_bytes: &[u8]) -> Result<(), OcrError> {
        self.layers = decode_model(model_bytes)?;
        Ok(())
    }

    fn run_inference(&self, input: &Tensor) -> Result<Tensor, OcrError> {
        if self.layers.is_empty() {
            return Err(OcrError::Backend("no model loaded"));
        }
        let mut x = input.clone();
        for layer in &self.layers {
            x = apply(layer, &x)?;
        }
        Ok(x)
    }
}

/// Serialises layers into the `TPTM` version 1 format (all f32).
pub fn encode_model(layers: &[Layer]) -> Vec<u8> {
    encode(layers, false)
}

/// Serialises layers into the `TPTM` version 2 format, storing weight tensors
/// as INT8 with a per-tensor scale. Biases stay f32.
pub fn encode_model_int8(layers: &[Layer]) -> Vec<u8> {
    encode(layers, true)
}

/// Writes one weight tensor, as f32 or as INT8 with a per-tensor scale.
fn put_weights(out: &mut Vec<u8>, w: &[f32], int8: bool) {
    if !int8 {
        put_f32s(out, w);
        return;
    }
    out.push(1);
    let max = w.iter().fold(0f32, |m, &v| m.max(libm::fabsf(v)));
    let scale = if max > 0.0 { max / 127.0 } else { 1.0 };
    put_u32(out, scale.to_bits());
    for &v in w {
        let q = libm::roundf(v / scale).clamp(-127.0, 127.0) as i8;
        out.push(q as u8);
    }
}

fn encode(layers: &[Layer], int8: bool) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    put_u32(&mut out, if int8 { VERSION_INT8 } else { VERSION });
    put_u32(&mut out, layers.len() as u32);
    for layer in layers {
        match layer {
            Layer::Conv2d { in_c, out_c, kh, kw, sh, sw, ph, pw, weight, bias } => {
                out.push(1);
                for v in [in_c, out_c, kh, kw, sh, sw, ph, pw] {
                    put_u32(&mut out, *v as u32);
                }
                put_weights(&mut out, weight, int8);
                put_f32s(&mut out, bias);
            }
            Layer::Relu => out.push(2),
            Layer::MaxPool2d { kh, kw, sh, sw } => {
                out.push(3);
                for v in [kh, kw, sh, sw] {
                    put_u32(&mut out, *v as u32);
                }
            }
            Layer::MeanOverHeight => out.push(4),
            Layer::ToSequence => out.push(5),
            Layer::Linear { in_f, out_f, weight, bias } => {
                out.push(6);
                put_u32(&mut out, *in_f as u32);
                put_u32(&mut out, *out_f as u32);
                put_weights(&mut out, weight, int8);
                put_f32s(&mut out, bias);
            }
            Layer::Upsample2x => out.push(7),
            Layer::Sigmoid => out.push(8),
        }
    }
    out
}

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_f32s(out: &mut Vec<u8>, v: &[f32]) {
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], OcrError> {
        let end = self.pos.checked_add(n).ok_or(OcrError::Backend("model offset overflow"))?;
        if end > self.buf.len() {
            return Err(OcrError::Backend("truncated model"));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, OcrError> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<usize, OcrError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
    }

    fn f32s(&mut self, n: usize) -> Result<Vec<f32>, OcrError> {
        let bytes = n.checked_mul(4).ok_or(OcrError::Backend("model size overflow"))?;
        let b = self.take(bytes)?;
        Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    /// Reads a weight tensor of `n` values, honouring the version's dtype byte.
    fn weights(&mut self, n: usize, version: usize) -> Result<Vec<f32>, OcrError> {
        if version == VERSION as usize {
            return self.f32s(n);
        }
        match self.u8()? {
            0 => self.f32s(n),
            1 => {
                let scale = f32::from_bits(self.u32()? as u32);
                let b = self.take(n)?;
                Ok(b.iter().map(|&q| (q as i8) as f32 * scale).collect())
            }
            _ => Err(OcrError::Backend("unknown weight dtype")),
        }
    }
}

fn decode_model(bytes: &[u8]) -> Result<Vec<Layer>, OcrError> {
    let mut r = Reader { buf: bytes, pos: 0 };
    if r.take(4)? != MAGIC {
        return Err(OcrError::Backend("bad model magic"));
    }
    let version = r.u32()?;
    if version != VERSION as usize && version != VERSION_INT8 as usize {
        return Err(OcrError::Backend("unsupported model version"));
    }
    let count = r.u32()?;
    let mut layers = Vec::new();
    for _ in 0..count {
        let layer = match r.u8()? {
            1 => {
                let (in_c, out_c, kh, kw, sh, sw, ph, pw) =
                    (r.u32()?, r.u32()?, r.u32()?, r.u32()?, r.u32()?, r.u32()?, r.u32()?, r.u32()?);
                if in_c == 0 || out_c == 0 || kh == 0 || kw == 0 || sh == 0 || sw == 0 {
                    return Err(OcrError::Backend("invalid conv parameters"));
                }
                let wn = out_c
                    .checked_mul(in_c)
                    .and_then(|v| v.checked_mul(kh))
                    .and_then(|v| v.checked_mul(kw))
                    .ok_or(OcrError::Backend("model size overflow"))?;
                let weight = r.weights(wn, version)?;
                let bias = r.f32s(out_c)?;
                Layer::Conv2d { in_c, out_c, kh, kw, sh, sw, ph, pw, weight, bias }
            }
            2 => Layer::Relu,
            3 => {
                let (kh, kw, sh, sw) = (r.u32()?, r.u32()?, r.u32()?, r.u32()?);
                if kh == 0 || kw == 0 || sh == 0 || sw == 0 {
                    return Err(OcrError::Backend("invalid pool parameters"));
                }
                Layer::MaxPool2d { kh, kw, sh, sw }
            }
            4 => Layer::MeanOverHeight,
            5 => Layer::ToSequence,
            6 => {
                let (in_f, out_f) = (r.u32()?, r.u32()?);
                let wn = in_f
                    .checked_mul(out_f)
                    .ok_or(OcrError::Backend("model size overflow"))?;
                let weight = r.weights(wn, version)?;
                let bias = r.f32s(out_f)?;
                Layer::Linear { in_f, out_f, weight, bias }
            }
            7 => Layer::Upsample2x,
            8 => Layer::Sigmoid,
            _ => return Err(OcrError::Backend("unknown layer tag")),
        };
        layers.push(layer);
    }
    if r.pos != bytes.len() {
        return Err(OcrError::Backend("trailing bytes in model"));
    }
    Ok(layers)
}

fn apply(layer: &Layer, x: &Tensor) -> Result<Tensor, OcrError> {
    match layer {
        Layer::Conv2d { in_c, out_c, kh, kw, sh, sw, ph, pw, weight, bias } => {
            let [n, c, h, w] = expect4(x)?;
            if n != 1 || c != *in_c || h + 2 * ph < *kh || w + 2 * pw < *kw {
                return Err(OcrError::Backend("conv input shape mismatch"));
            }
            let oh = (h + 2 * ph - kh) / sh + 1;
            let ow = (w + 2 * pw - kw) / sw + 1;
            let out = conv2d(
                x.data(),
                ConvShape { in_c: c, h, w, out_c: *out_c, kh: *kh, kw: *kw, sh: *sh, sw: *sw, ph: *ph, pw: *pw },
                weight,
                bias,
            );
            Tensor::new(vec![1, *out_c, oh, ow], out)
        }
        Layer::Relu => apply_elementwise(x, |v| if v > 0.0 { v } else { 0.0 }),
        Layer::Sigmoid => apply_elementwise(x, |v| 1.0 / (1.0 + libm::expf(-v))),
        Layer::Upsample2x => {
            let [n, c, h, w] = expect4(x)?;
            if n != 1 {
                return Err(OcrError::Backend("upsample input must have batch 1"));
            }
            let src = x.data();
            let (oh, ow) = (h * 2, w * 2);
            let mut out = vec![0f32; c * oh * ow];
            for ci in 0..c {
                for oy in 0..oh {
                    for ox in 0..ow {
                        out[(ci * oh + oy) * ow + ox] = src[(ci * h + oy / 2) * w + ox / 2];
                    }
                }
            }
            Tensor::new(vec![1, c, oh, ow], out)
        }
        Layer::MaxPool2d { kh, kw, sh, sw } => {
            let [n, c, h, w] = expect4(x)?;
            if n != 1 || h < *kh || w < *kw {
                return Err(OcrError::Backend("pool input shape mismatch"));
            }
            let oh = (h - kh) / sh + 1;
            let ow = (w - kw) / sw + 1;
            let src = x.data();
            let mut out = vec![f32::NEG_INFINITY; c * oh * ow];
            for ci in 0..c {
                for oy in 0..oh {
                    for ox in 0..ow {
                        let mut best = f32::NEG_INFINITY;
                        for i in 0..*kh {
                            for j in 0..*kw {
                                let v = src[(ci * h + oy * sh + i) * w + ox * sw + j];
                                if v > best {
                                    best = v;
                                }
                            }
                        }
                        out[(ci * oh + oy) * ow + ox] = best;
                    }
                }
            }
            Tensor::new(vec![1, c, oh, ow], out)
        }
        Layer::MeanOverHeight => {
            let [n, c, h, w] = expect4(x)?;
            if n != 1 || h == 0 {
                return Err(OcrError::Backend("mean input shape mismatch"));
            }
            let src = x.data();
            let mut out = vec![0f32; c * w];
            for ci in 0..c {
                for xi in 0..w {
                    let mut s = 0f32;
                    for y in 0..h {
                        s += src[(ci * h + y) * w + xi];
                    }
                    out[ci * w + xi] = s / h as f32;
                }
            }
            Tensor::new(vec![1, c, 1, w], out)
        }
        Layer::ToSequence => {
            let [n, c, h, w] = expect4(x)?;
            if n != 1 || h != 1 {
                return Err(OcrError::Backend("sequence input must be [1, C, 1, W]"));
            }
            let src = x.data();
            let mut out = vec![0f32; w * c];
            for t in 0..w {
                for ci in 0..c {
                    out[t * c + ci] = src[ci * w + t];
                }
            }
            Tensor::new(vec![w, c], out)
        }
        Layer::Linear { in_f, out_f, weight, bias } => {
            let shape = x.shape();
            if shape.len() != 2 || shape[1] != *in_f {
                return Err(OcrError::Backend("linear input shape mismatch"));
            }
            let t = shape[0];
            let src = x.data();
            let mut out = vec![0f32; t * out_f];
            for ti in 0..t {
                let row = &src[ti * in_f..(ti + 1) * in_f];
                for o in 0..*out_f {
                    let wr = &weight[o * in_f..(o + 1) * in_f];
                    let mut acc = bias[o];
                    for (a, b) in wr.iter().zip(row) {
                        acc += a * b;
                    }
                    out[ti * out_f + o] = acc;
                }
            }
            Tensor::new(vec![t, *out_f], out)
        }
    }
}

/// Shape of a convolution, for [`conv2d`].
#[derive(Clone, Copy)]
struct ConvShape {
    in_c: usize,
    h: usize,
    w: usize,
    out_c: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
}

/// Zero-padded 2-D convolution. Input is `[in_c, h, w]`, output is `[out_c, oh, ow]`.
///
/// For each kernel tap, the output rows and columns whose input position falls
/// inside the image are found once. The inner loop is then a contiguous
/// multiply-add over slices, with no per-pixel bounds checks. The compiler can
/// vectorise it. Results match the direct formula (see the tests).
fn conv2d(src: &[f32], sh_: ConvShape, weight: &[f32], bias: &[f32]) -> Vec<f32> {
    let ConvShape { in_c, h, w, out_c, kh, kw, sh, sw, ph, pw } = sh_;
    let oh = (h + 2 * ph - kh) / sh + 1;
    let ow = (w + 2 * pw - kw) / sw + 1;
    let plane = oh * ow;
    let mut out = vec![0f32; out_c * plane];
    for o in 0..out_c {
        out[o * plane..(o + 1) * plane].iter_mut().for_each(|v| *v = bias[o]);
    }
    for o in 0..out_c {
        let out_o = &mut out[o * plane..(o + 1) * plane];
        for ci in 0..in_c {
            let in_c_plane = &src[ci * h * w..(ci + 1) * h * w];
            for i in 0..kh {
                for j in 0..kw {
                    let wv = weight[((o * in_c + ci) * kh + i) * kw + j];
                    if wv == 0.0 {
                        continue;
                    }
                    // Output columns whose input column ox*sw + j - pw lies in [0, w).
                    let ox_lo = if j >= pw { 0 } else { (pw - j).div_ceil(sw) };
                    let ox_hi = if w + pw > j { (w + pw - j).div_ceil(sw).min(ow) } else { 0 };
                    if ox_lo >= ox_hi {
                        continue;
                    }
                    for oy in 0..oh {
                        let iy = (oy * sh + i) as isize - ph as isize;
                        if iy < 0 || iy >= h as isize {
                            continue;
                        }
                        let in_row = &in_c_plane[iy as usize * w..(iy as usize + 1) * w];
                        let out_row = &mut out_o[oy * ow..(oy + 1) * ow];
                        if sw == 1 {
                            // Contiguous: input column is ox + j - pw.
                            let base = ox_lo + j - pw;
                            let src_cols = &in_row[base..base + (ox_hi - ox_lo)];
                            for (dst, &v) in out_row[ox_lo..ox_hi].iter_mut().zip(src_cols) {
                                *dst += wv * v;
                            }
                        } else {
                            for (ox, dst) in out_row.iter_mut().enumerate().take(ox_hi).skip(ox_lo) {
                                let ix = ox * sw + j - pw;
                                *dst += wv * in_row[ix];
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

fn apply_elementwise(x: &Tensor, f: impl Fn(f32) -> f32) -> Result<Tensor, OcrError> {
    let data = x.data().iter().map(|&v| f(v)).collect();
    Tensor::new(x.shape().to_vec(), data)
}

fn expect4(x: &Tensor) -> Result<[usize; 4], OcrError> {
    match x.shape() {
        [n, c, h, w] => Ok([*n, *c, *h, *w]),
        _ => Err(OcrError::Backend("expected a 4-D tensor")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(shape: &[usize], data: &[f32]) -> Tensor {
        Tensor::new(shape.to_vec(), data.to_vec()).unwrap()
    }

    /// Direct-formula convolution, used as the reference in tests.
    fn conv_reference(src: &[f32], s: ConvShape, weight: &[f32], bias: &[f32]) -> Vec<f32> {
        let oh = (s.h + 2 * s.ph - s.kh) / s.sh + 1;
        let ow = (s.w + 2 * s.pw - s.kw) / s.sw + 1;
        let mut out = vec![0f32; s.out_c * oh * ow];
        for o in 0..s.out_c {
            for oy in 0..oh {
                for ox in 0..ow {
                    let mut acc = bias[o];
                    for ci in 0..s.in_c {
                        for i in 0..s.kh {
                            for j in 0..s.kw {
                                let iy = (oy * s.sh + i) as isize - s.ph as isize;
                                let ix = (ox * s.sw + j) as isize - s.pw as isize;
                                if iy < 0 || ix < 0 || iy >= s.h as isize || ix >= s.w as isize {
                                    continue;
                                }
                                let wv = weight[((o * s.in_c + ci) * s.kh + i) * s.kw + j];
                                acc += wv * src[(ci * s.h + iy as usize) * s.w + ix as usize];
                            }
                        }
                    }
                    out[(o * oh + oy) * ow + ox] = acc;
                }
            }
        }
        out
    }

    #[test]
    fn optimised_conv_matches_reference() {
        let mut seed = 12345u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        };
        let cases = [
            (1usize, 1usize, 3usize, 3usize, 1usize, 1usize, 1usize, 1usize, 9usize, 7usize),
            (2, 3, 3, 3, 2, 2, 1, 1, 10, 13),
            (3, 2, 5, 1, 1, 2, 2, 0, 8, 9),
            (2, 2, 1, 5, 1, 1, 0, 2, 6, 11),
            (1, 4, 3, 3, 2, 1, 0, 1, 11, 6),
        ];
        for (in_c, out_c, kh, kw, sh, sw, ph, pw, h, w) in cases {
            let s = ConvShape { in_c, h, w, out_c, kh, kw, sh, sw, ph, pw };
            let src: Vec<f32> = (0..in_c * h * w).map(|_| rnd()).collect();
            let weight: Vec<f32> = (0..out_c * in_c * kh * kw).map(|_| rnd()).collect();
            let bias: Vec<f32> = (0..out_c).map(|_| rnd()).collect();
            let fast = conv2d(&src, s, &weight, &bias);
            let slow = conv_reference(&src, s, &weight, &bias);
            assert_eq!(fast.len(), slow.len());
            for (a, b) in fast.iter().zip(&slow) {
                assert!((a - b).abs() < 1e-4, "case {:?}: {a} vs {b}", (in_c, out_c, kh, kw, sh, sw, ph, pw));
            }
        }
    }

    #[test]
    fn one_by_one_conv_is_affine() {
        let net = NativeBackend::from_layers(vec![Layer::Conv2d {
            in_c: 1, out_c: 1, kh: 1, kw: 1, sh: 1, sw: 1, ph: 0, pw: 0,
            weight: vec![2.0], bias: vec![1.0],
        }]);
        let out = net.run_inference(&t(&[1, 1, 2, 2], &[0.0, 1.0, 2.0, 3.0])).unwrap();
        assert_eq!(out.shape(), &[1, 1, 2, 2]);
        assert_eq!(out.data(), &[1.0, 3.0, 5.0, 7.0]);
    }

    #[test]
    fn padded_sum_kernel_counts_neighbours() {
        let net = NativeBackend::from_layers(vec![Layer::Conv2d {
            in_c: 1, out_c: 1, kh: 3, kw: 3, sh: 1, sw: 1, ph: 1, pw: 1,
            weight: vec![1.0; 9], bias: vec![0.0],
        }]);
        let input = t(&[1, 1, 3, 3], &[1.0; 9]);
        let out = net.run_inference(&input).unwrap();
        // Corner sees 4 pixels, edge sees 6, centre sees 9.
        assert_eq!(out.data()[0], 4.0);
        assert_eq!(out.data()[1], 6.0);
        assert_eq!(out.data()[4], 9.0);
    }

    #[test]
    fn relu_and_max_pool() {
        let net = NativeBackend::from_layers(vec![
            Layer::Relu,
            Layer::MaxPool2d { kh: 2, kw: 2, sh: 2, sw: 2 },
        ]);
        let out = net.run_inference(&t(&[1, 1, 2, 4], &[-1.0, 2.0, 3.0, -4.0, 5.0, -6.0, 0.5, 1.0])).unwrap();
        assert_eq!(out.shape(), &[1, 1, 1, 2]);
        assert_eq!(out.data(), &[5.0, 3.0]); // windows {0,2,5,0} and {3,0,0.5,1}
    }

    #[test]
    fn sequence_head_produces_t_by_classes() {
        // [1, 2, 2, 3] -> mean over H -> [1, 2, 1, 3] -> sequence [3, 2] -> linear to 2 classes.
        let net = NativeBackend::from_layers(vec![
            Layer::MeanOverHeight,
            Layer::ToSequence,
            Layer::Linear { in_f: 2, out_f: 2, weight: vec![1.0, 0.0, 0.0, 1.0], bias: vec![0.0, 0.5] },
        ]);
        // channel 0 rows: [1,2,3] and [3,4,5]; channel 1 rows: [0,0,0] and [2,2,2]
        let input = t(&[1, 2, 2, 3], &[1., 2., 3., 3., 4., 5., 0., 0., 0., 2., 2., 2.]);
        let out = net.run_inference(&input).unwrap();
        assert_eq!(out.shape(), &[3, 2]);
        // column means: ch0 = [2,3,4], ch1 = [1,1,1]
        assert_eq!(out.data(), &[2.0, 1.5, 3.0, 1.5, 4.0, 1.5]);
    }

    #[test]
    fn model_round_trips_through_bytes() {
        let layers = vec![
            Layer::Conv2d {
                in_c: 1, out_c: 2, kh: 3, kw: 3, sh: 1, sw: 1, ph: 1, pw: 1,
                weight: (0..18).map(|i| i as f32 * 0.1 - 0.9).collect(),
                bias: vec![0.1, -0.2],
            },
            Layer::Relu,
            Layer::MaxPool2d { kh: 2, kw: 2, sh: 2, sw: 2 },
            Layer::MeanOverHeight,
            Layer::ToSequence,
            Layer::Linear { in_f: 2, out_f: 3, weight: vec![0.5; 6], bias: vec![0.0; 3] },
        ];
        let bytes = encode_model(&layers);
        let mut loaded = NativeBackend::new();
        loaded.load_model(&bytes).unwrap();
        assert_eq!(loaded.layers(), &layers[..]);

        let input = t(&[1, 1, 4, 6], &[0.5; 24]);
        let a = NativeBackend::from_layers(layers).run_inference(&input).unwrap();
        let b = loaded.run_inference(&input).unwrap();
        assert_eq!(a, b);
        assert_eq!(b.shape(), &[3, 3]);
    }

    #[test]
    fn upsample_and_sigmoid() {
        let net = NativeBackend::from_layers(vec![Layer::Upsample2x, Layer::Sigmoid]);
        let out = net.run_inference(&t(&[1, 1, 1, 2], &[0.0, 1.0])).unwrap();
        assert_eq!(out.shape(), &[1, 1, 2, 4]);
        let half = 0.5f32;
        assert!((out.data()[0] - half).abs() < 1e-6);
        assert_eq!(out.data()[0], out.data()[1]);
        // Row 0 is [s(0), s(0), s(1), s(1)]. Row 1 starts again with s(0).
        let s1 = 1.0 / (1.0 + libm::expf(-1.0));
        assert!((out.data()[2] - s1).abs() < 1e-6 && (out.data()[3] - s1).abs() < 1e-6);
        assert!((out.data()[4] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn int8_model_is_smaller_and_close_to_f32() {
        let weight: Vec<f32> = (0..36).map(|i| libm::sinf(i as f32) * 0.8).collect();
        let layers = vec![
            Layer::Conv2d {
                in_c: 4, out_c: 1, kh: 3, kw: 3, sh: 1, sw: 1, ph: 1, pw: 1,
                weight: weight.clone(), bias: vec![0.25],
            },
        ];
        let f32_bytes = encode_model(&layers);
        let i8_bytes = encode_model_int8(&layers);
        assert!(i8_bytes.len() < f32_bytes.len());

        let mut q = NativeBackend::new();
        q.load_model(&i8_bytes).unwrap();
        let Layer::Conv2d { weight: dq, .. } = &q.layers()[0] else { panic!("conv expected") };
        let max_err = weight.iter().zip(dq).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(max_err <= 0.8 / 127.0 + 1e-6, "max error {max_err}");
    }

    #[test]
    fn rejects_malformed_models() {
        let mut nb = NativeBackend::new();
        assert_eq!(nb.load_model(b"NOPE\x01\0\0\0\0\0\0\0"), Err(OcrError::Backend("bad model magic")));

        let good = encode_model(&[Layer::Relu]);
        assert_eq!(nb.load_model(&good[..good.len() - 1]), Err(OcrError::Backend("truncated model")));

        let mut extra = good.clone();
        extra.push(0);
        assert_eq!(nb.load_model(&extra), Err(OcrError::Backend("trailing bytes in model")));
    }

    #[test]
    fn shape_mismatch_is_an_error() {
        let net = NativeBackend::from_layers(vec![Layer::ToSequence]);
        assert!(net.run_inference(&t(&[1, 1, 2, 2], &[0.0; 4])).is_err());
        assert_eq!(
            NativeBackend::new().run_inference(&t(&[1, 1], &[0.0])),
            Err(OcrError::Backend("no model loaded"))
        );
    }
}
