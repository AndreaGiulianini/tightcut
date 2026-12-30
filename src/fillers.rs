//! Filled-pause detection ("ehm", "eee", "mmm") straight from the audio.
//!
//! This is `classla/wav2vecbert2-filledPause`: a w2v-BERT 2.0 encoder with a
//! two-class head that labels every 20 ms frame. It listens to the sound rather
//! than reading a transcript, so it finds the hesitations that speech
//! recognisers are trained to leave out.

use crate::fbank::{FEATURES, Fbank};
use crate::media::RATE;
use crate::plan::Span;
use anyhow::Result;
use candle_core::{D, DType, Device, IndexOp, Tensor};
use candle_nn::{LayerNorm, Module, VarBuilder, layer_norm};
use std::path::Path;

const LAYERS: usize = 24;
const HIDDEN: usize = 1024;
const HEADS: usize = 16;
const HEAD: usize = HIDDEN / HEADS;
/// Attention scores are divided by sqrt(HEAD).
const SCALE: f64 = 0.125;
const KERNEL: usize = 31;
const LEFT: usize = 64;
const RIGHT: usize = 8;

/// Seconds per model frame.
const FRAME: f64 = 0.02;
/// The model sees 20 s at a time; the outer 2 s of each window only give context.
const WINDOW: usize = 1000;
const MARGIN: usize = 100;
const SAMPLES_PER_FRAME: usize = RATE / 50;

/// Like `candle_nn::Linear`, but laid out for speed on Metal: the weight is stored
/// transposed and contiguous, and the bias is its last row, fed by a column of
/// ones, because broadcast additions are as slow as the matrix product itself.
struct Linear {
    weight: Tensor,
    has_bias: bool,
}

impl Linear {
    fn new(weight: Tensor, bias: Option<Tensor>) -> candle_core::Result<Self> {
        let has_bias = bias.is_some();
        let weight = match bias {
            Some(bias) => Tensor::cat(&[weight.t()?, bias.unsqueeze(0)?], 0)?,
            None => weight.t()?,
        };
        Ok(Self { weight: weight.contiguous()?, has_bias })
    }
}

fn linear(input: usize, output: usize, vb: VarBuilder) -> candle_core::Result<Linear> {
    Linear::new(vb.get((output, input), "weight")?, Some(vb.get(output, "bias")?))
}

impl Module for Linear {
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let (b, t, c) = x.dims3()?;
        let mut x = x.reshape((b * t, c))?;
        if self.has_bias {
            x = Tensor::cat(&[&x, &Tensor::ones((b * t, 1), x.dtype(), x.device())?], 1)?;
        }
        x.matmul(&self.weight)?.reshape((b, t, ()))
    }
}

struct FeedForward {
    norm: LayerNorm,
    up: Linear,
    down: Linear,
}

impl FeedForward {
    fn new(vb: &VarBuilder, name: &str) -> candle_core::Result<Self> {
        Ok(Self {
            norm: layer_norm(HIDDEN, 1e-5, vb.pp(format!("{name}_layer_norm")))?,
            up: linear(HIDDEN, 4 * HIDDEN, vb.pp(name).pp("intermediate_dense"))?,
            down: linear(4 * HIDDEN, HIDDEN, vb.pp(name).pp("output_dense"))?,
        })
    }

    /// Conformer half-step: `x + ffn(x) / 2`.
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let y = self.norm.forward(x)?.apply(&self.up)?.silu()?.apply(&self.down)?;
        x + (y * 0.5)?
    }
}

struct Attention {
    norm: LayerNorm,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    distances: Tensor,
}

impl Attention {
    fn new(vb: &VarBuilder) -> candle_core::Result<Self> {
        let attn = vb.pp("self_attn");
        let distances = attn.get((LEFT + RIGHT + 1, HEAD), "distance_embedding.weight")?;
        Ok(Self {
            norm: layer_norm(HIDDEN, 1e-5, vb.pp("self_attn_layer_norm"))?,
            q: linear(HIDDEN, HIDDEN, attn.pp("linear_q"))?,
            k: linear(HIDDEN, HIDDEN, attn.pp("linear_k"))?,
            v: linear(HIDDEN, HIDDEN, attn.pp("linear_v"))?,
            out: linear(HIDDEN, HIDDEN, attn.pp("linear_out"))?,
            distances: (distances.t()?.contiguous()? * SCALE)?,
        })
    }

    /// `offsets` is the table of clamped relative positions, one copy per head.
    fn forward(&self, x: &Tensor, offsets: &Tensor) -> candle_core::Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let y = self.norm.forward(x)?;
        let heads = |l: &Linear| -> candle_core::Result<Tensor> {
            y.apply(l)?.reshape((b, t, HEADS, HEAD))?.transpose(1, 2)?.contiguous()
        };
        let (q, k, v) = (heads(&self.q)?, heads(&self.k)?, heads(&self.v)?);
        // Only LEFT + RIGHT + 1 distinct relative positions exist, so score each
        // query against those once and look the results up, instead of building
        // the full (time, time, head) embedding.
        let bias = q.broadcast_matmul(&self.distances)?;
        let bias = bias.gather(offsets, 3)?;
        let y = if x.device().is_metal() {
            candle_nn::ops::sdpa(&q, &k, &v, Some(&bias), false, SCALE as f32, 1.0)?
        } else {
            let scores = ((q.matmul(&k.t()?.contiguous()?)? * SCALE)? + bias)?;
            candle_nn::ops::softmax_last_dim(&scores)?.matmul(&v)?
        };
        x + y.transpose(1, 2)?.reshape((b, t, HIDDEN))?.apply(&self.out)?
    }
}

/// The depthwise convolution works on blocks of this many output frames.
const BLOCK: usize = 40;
const SPAN: usize = BLOCK + KERNEL - 1;

struct Convolution {
    norm: LayerNorm,
    gate: Linear,
    depthwise: Tensor,
    depthwise_norm: LayerNorm,
    out: Linear,
}

impl Convolution {
    fn new(vb: &VarBuilder) -> candle_core::Result<Self> {
        let vb = vb.pp("conv_module");
        // Causal depthwise convolution as a batched matrix product: each block of
        // output frames is its input span times a banded matrix, one matrix per
        // channel. Candle would otherwise run 1024 separate convolutions.
        let kernel = vb.get((HIDDEN, 1, KERNEL), "depthwise_conv.weight")?;
        let kernel = kernel.squeeze(1)?.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        let mut banded = vec![0f32; HIDDEN * SPAN * BLOCK];
        for (channel, taps) in kernel.iter().enumerate() {
            for out in 0..BLOCK {
                for (k, tap) in taps.iter().enumerate() {
                    banded[(channel * SPAN + out + k) * BLOCK + out] = *tap;
                }
            }
        }
        let depthwise = Tensor::from_vec(banded, (HIDDEN, SPAN, BLOCK), vb.device())?;
        // Width-1 convolutions are linear layers over the channels.
        let pointwise = |name: &str, out: usize| -> candle_core::Result<Linear> {
            Linear::new(vb.get((out, HIDDEN, 1), &format!("{name}.weight"))?.squeeze(2)?, None)
        };
        Ok(Self {
            norm: layer_norm(HIDDEN, 1e-5, vb.pp("layer_norm"))?,
            gate: pointwise("pointwise_conv1", 2 * HIDDEN)?,
            depthwise: depthwise.to_dtype(vb.dtype())?,
            depthwise_norm: layer_norm(HIDDEN, 1e-5, vb.pp("depthwise_layer_norm"))?,
            out: pointwise("pointwise_conv2", HIDDEN)?,
        })
    }

    /// `spans` lists the SPAN input frames read by each block, block after block.
    fn forward(&self, x: &Tensor, spans: &Tensor) -> candle_core::Result<Tensor> {
        let (_, t, _) = x.dims3()?;
        let blocks = t.div_ceil(BLOCK);
        let y = self.norm.forward(x)?.apply(&self.gate)?;
        let y = (y.narrow(D::Minus1, 0, HIDDEN)?
            * candle_nn::ops::sigmoid(&y.narrow(D::Minus1, HIDDEN, HIDDEN)?)?)?;
        let y = y.squeeze(0)?.t()?.contiguous()?;
        let y = y.pad_with_zeros(1, KERNEL - 1, blocks * BLOCK - t)?;
        let y = y.index_select(spans, 1)?.reshape((HIDDEN, blocks, SPAN))?;
        let y = y.matmul(&self.depthwise)?.reshape((HIDDEN, blocks * BLOCK))?;
        let y = y.narrow(1, 0, t)?.t()?.contiguous()?.unsqueeze(0)?;
        x + self.depthwise_norm.forward(&y)?.silu()?.apply(&self.out)?
    }
}

struct Layer {
    ffn1: FeedForward,
    attention: Attention,
    convolution: Convolution,
    ffn2: FeedForward,
    norm: LayerNorm,
}

pub struct FillerModel {
    fbank: Fbank,
    input_norm: LayerNorm,
    input: Linear,
    layers: Vec<Layer>,
    classifier: Linear,
    device: Device,
    dtype: DType,
}

impl FillerModel {
    pub fn load(weights: &Path) -> Result<Self> {
        let device = if candle_core::utils::metal_is_available() {
            Device::new_metal(0)?
        } else {
            Device::cuda_if_available(0)?
        };
        let dtype = if device.is_cpu() { DType::F32 } else { DType::F16 };
        // SAFETY: the file is ours, in the model cache, and is replaced by rename only.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[weights], dtype, &device)? };
        let base = vb.pp("wav2vec2_bert");
        let layers = (0..LAYERS)
            .map(|i| {
                let vb = base.pp("encoder.layers").pp(i);
                Ok(Layer {
                    ffn1: FeedForward::new(&vb, "ffn1")?,
                    attention: Attention::new(&vb)?,
                    convolution: Convolution::new(&vb)?,
                    ffn2: FeedForward::new(&vb, "ffn2")?,
                    norm: layer_norm(HIDDEN, 1e-5, vb.pp("final_layer_norm"))?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            fbank: Fbank::new(),
            input_norm: layer_norm(FEATURES, 1e-5, base.pp("feature_projection.layer_norm"))?,
            input: linear(FEATURES, HIDDEN, base.pp("feature_projection.projection"))?,
            layers,
            classifier: linear(HIDDEN, 2, vb.pp("classifier"))?,
            device,
            dtype,
        })
    }

    /// Probability of a filled pause for every 20 ms frame of `pcm` (16 kHz mono).
    /// `progress` receives the number of seconds done so far.
    pub fn probabilities(&self, pcm: &[f32], progress: impl Fn(f64)) -> Result<Vec<f32>> {
        let total = pcm.len() / SAMPLES_PER_FRAME;
        let mut out = vec![0f32; total];
        let mut start = 0;
        while start < total {
            let end = (start + WINDOW).min(total);
            let probs = self.window(&pcm[start * SAMPLES_PER_FRAME..end * SAMPLES_PER_FRAME])?;
            let from = if start == 0 { 0 } else { MARGIN };
            let to = if end == total { probs.len() } else { WINDOW - MARGIN };
            if from < to {
                out[start + from..start + to].copy_from_slice(&probs[from..to]);
            }
            progress(end as f64 * FRAME);
            if end == total {
                break;
            }
            start += WINDOW - 2 * MARGIN;
        }
        Ok(out)
    }

    fn window(&self, pcm: &[f32]) -> Result<Vec<f32>> {
        let (t, features) = self.fbank.compute(pcm);
        if t == 0 {
            return Ok(vec![]);
        }
        let offset = |q: usize, k: usize| (k + LEFT).saturating_sub(q).min(LEFT + RIGHT) as u32;
        let offsets: Vec<u32> = (0..t)
            .flat_map(|q| (0..t).map(move |k| offset(q, k)))
            .collect::<Vec<_>>()
            .repeat(HEADS);
        let offsets = Tensor::from_vec(offsets, (1, HEADS, t, t), &self.device)?;
        let spans: Vec<u32> = (0..t.div_ceil(BLOCK))
            .flat_map(|block| (block * BLOCK) as u32..(block * BLOCK + SPAN) as u32)
            .collect();
        let spans = Tensor::new(spans, &self.device)?;

        let x = Tensor::from_vec(features, (1, t, FEATURES), &self.device)?.to_dtype(self.dtype)?;
        let mut x = self.input_norm.forward(&x)?.apply(&self.input)?;
        for layer in &self.layers {
            x = layer.ffn1.forward(&x)?;
            x = layer.attention.forward(&x, &offsets)?;
            x = layer.convolution.forward(&x, &spans)?;
            x = layer.norm.forward(&layer.ffn2.forward(&x)?)?;
        }
        let logits = x.apply(&self.classifier)?.to_dtype(DType::F32)?;
        Ok(candle_nn::ops::softmax_last_dim(&logits)?.i((0, .., 1))?.to_vec1()?)
    }
}

/// A run of frames counts as a filled pause when it is long enough and the model
/// is confident over the whole of it, not just at the peak.
const MIN_LENGTH: f64 = 0.16;
const MIN_CONFIDENCE: f32 = 0.8;

pub fn spans(probs: &[f32]) -> Vec<Span> {
    let mut out = vec![];
    let mut i = 0;
    while i < probs.len() {
        let run = probs[i..].iter().take_while(|p| **p >= 0.5).count();
        if run > 0 {
            let mean = probs[i..i + run].iter().sum::<f32>() / run as f32;
            if run as f64 * FRAME >= MIN_LENGTH && mean >= MIN_CONFIDENCE {
                out.push(Span::new(i as f64 * FRAME, (i + run) as f64 * FRAME));
            }
        }
        i += run + 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_long_and_confident_runs_count() {
        let mut probs = vec![0.0; 100];
        probs[10..20].fill(0.9);
        probs[30..36].fill(0.9); // 0.12 s, too short
        probs[50..70].fill(0.6); // never sure
        probs[90..].fill(0.95); // up to the end
        let expected = [Span::new(0.2, 0.4), Span::new(1.8, 2.0)];
        let found = spans(&probs);
        assert_eq!(found.len(), expected.len());
        for (a, b) in found.iter().zip(&expected) {
            assert!((a.start - b.start).abs() < 1e-9 && (a.end - b.end).abs() < 1e-9, "{a:?}");
        }
    }
}
