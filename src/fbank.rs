//! Kaldi-style log-mel features, matching the SeamlessM4T extractor that
//! w2v-BERT 2.0 was trained with.

use crate::media::RATE;
use realfft::{RealFftPlanner, RealToComplex};
use std::sync::Arc;

const FRAME: usize = RATE / 40; // 25 ms
const HOP: usize = RATE / 100; // 10 ms
const FFT: usize = 512;
const BINS: usize = FFT / 2 + 1;
const MELS: usize = 80;
/// Two consecutive 10 ms frames are stacked into one 20 ms model frame.
pub const FEATURES: usize = MELS * 2;

pub struct Fbank {
    fft: Arc<dyn RealToComplex<f32>>,
    window: Vec<f32>,
    /// For each mel band: first FFT bin and the weights from there on.
    filters: Vec<(usize, Vec<f32>)>,
}

impl Fbank {
    pub fn new() -> Self {
        let window = (0..FRAME)
            .map(|i| {
                let phase = 2.0 * std::f64::consts::PI * i as f64 / (FRAME - 1) as f64;
                (0.5 - 0.5 * phase.cos()).powf(0.85) as f32 // Povey window
            })
            .collect();
        Self { fft: RealFftPlanner::new().plan_fft_forward(FFT), window, filters: mel_filters() }
    }

    /// Returns `(frames, data)`: 20 ms frames of [`FEATURES`] values, normalised
    /// per mel band over the whole of `pcm` (16 kHz mono).
    pub fn compute(&self, pcm: &[f32]) -> (usize, Vec<f32>) {
        let frames = if pcm.len() < FRAME { 0 } else { (pcm.len() - FRAME) / HOP + 1 };
        let mut mel = vec![0f32; frames * MELS];
        let mut buf = vec![0f32; FFT];
        let mut spectrum = self.fft.make_output_vec();
        let mut scratch = self.fft.make_scratch_vec();
        for (f, out) in mel.as_chunks_mut::<MELS>().0.iter_mut().enumerate() {
            let frame = &pcm[f * HOP..f * HOP + FRAME];
            let mean = frame.iter().sum::<f32>() / FRAME as f32;
            buf.fill(0.0);
            let mut previous = frame[0] - mean;
            for i in 0..FRAME {
                let x = frame[i] - mean;
                buf[i] = (x - 0.97 * previous) * 32768.0 * self.window[i];
                previous = x;
            }
            self.fft
                .process_with_scratch(&mut buf, &mut spectrum, &mut scratch)
                .expect("FFT buffers have fixed sizes");
            for (o, (first, weights)) in out.iter_mut().zip(&self.filters) {
                let energy: f32 =
                    weights.iter().zip(&spectrum[*first..]).map(|(w, c)| w * c.norm_sqr()).sum();
                *o = energy.max(f32::EPSILON).ln();
            }
        }
        normalise(&mut mel, frames);
        let stacked = frames / 2;
        mel.truncate(stacked * FEATURES);
        (stacked, mel)
    }
}

/// Zero mean, unit (sample) variance for each mel band.
fn normalise(mel: &mut [f32], frames: usize) {
    if frames < 2 {
        return;
    }
    for band in 0..MELS {
        let values = || (0..frames).map(|f| f * MELS + band);
        let mean = values().map(|i| mel[i] as f64).sum::<f64>() / frames as f64;
        let var =
            values().map(|i| (mel[i] as f64 - mean).powi(2)).sum::<f64>() / (frames - 1) as f64;
        let scale = 1.0 / (var + 1e-7).sqrt();
        for i in values() {
            mel[i] = ((mel[i] as f64 - mean) * scale) as f32;
        }
    }
}

/// Triangular filters, equally spaced and linear on the Kaldi mel scale.
fn mel_filters() -> Vec<(usize, Vec<f32>)> {
    let mel = |hz: f64| 1127.0 * (1.0 + hz / 700.0).ln();
    let (low, high) = (mel(20.0), mel(RATE as f64 / 2.0));
    let step = (high - low) / (MELS + 1) as f64;
    (0..MELS)
        .map(|m| {
            let (left, centre) = (low + step * m as f64, low + step * (m + 1) as f64);
            let weights: Vec<f64> = (0..BINS)
                .map(|bin| {
                    let x = mel((bin * RATE) as f64 / FFT as f64);
                    ((x - left) / step).min((centre + step - x) / step).max(0.0)
                })
                .collect();
            let first = weights.iter().position(|w| *w > 0.0).unwrap_or(0);
            let last = weights.iter().rposition(|w| *w > 0.0).unwrap_or(0);
            (first, weights[first..=last].iter().map(|w| *w as f32).collect())
        })
        .collect()
}
