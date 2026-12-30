//! Joins stretches of raw audio, exact to the sample and without clicks.

use crate::media::AudioFormat;
use crate::plan::Span;
use anyhow::Result;
use std::f32::consts::FRAC_PI_2;
use std::io::{self, Read, Write};

/// Half the length of the crossfade that hides each joint, in seconds.
const HALF_FADE: f64 = 0.008;

/// Copies the kept spans of interleaved f32 audio, crossfading over the joints.
/// The fade uses the sound just outside each span, so it does not change the
/// length of the result.
pub fn splice(
    input: impl Read,
    mut output: impl Write,
    format: AudioFormat,
    keeps: &[Span],
) -> Result<()> {
    let channels = format.channels as usize;
    let second = format.rate as i64;
    let half = (HALF_FADE * format.rate as f64) as i64;
    let silence = vec![0f32; 2 * half as usize * channels];

    let mut source = Source { input, channels, position: 0 };
    let mut tail = silence.clone(); // the sound around the end of the last span
    for (i, keep) in keeps.iter().enumerate() {
        let [from, to] = [keep.start, keep.end].map(|t| (t * format.rate as f64).round() as i64);
        let joint = crossfade(&tail, &source.read(from - half, from + half)?, channels);
        // Before the first span there is nothing to fade from.
        let skip = if i == 0 { half as usize * channels } else { 0 };
        output.write_all(&to_bytes(&joint[skip..]))?;
        let mut at = from + half;
        while at < to - half {
            let next = (at + second).min(to - half);
            output.write_all(&to_bytes(&source.read(at, next)?))?;
            at = next;
        }
        tail = source.read(to - half, to + half)?;
    }
    let end = crossfade(&tail, &silence, channels);
    output.write_all(&to_bytes(&end[..half as usize * channels]))?;
    Ok(output.flush()?)
}

/// Fades from `old` to `new` with constant power.
fn crossfade(old: &[f32], new: &[f32], channels: usize) -> Vec<f32> {
    let length = (old.len() / channels) as f32;
    let mix = |(i, (old, new)): (usize, (&f32, &f32))| {
        let angle = ((i / channels) as f32 + 0.5) / length * FRAC_PI_2;
        old * angle.cos() + new * angle.sin()
    };
    old.iter().zip(new).enumerate().map(mix).collect()
}

/// Audio that can only be read forwards. Positions count samples per channel.
struct Source<R> {
    input: R,
    channels: usize,
    position: i64,
}

impl<R: Read> Source<R> {
    /// The samples in a range that starts at or after the end of the last one.
    /// Those before the start of the audio, or after its end, are silent.
    fn read(&mut self, from: i64, to: i64) -> Result<Vec<f32>> {
        let bytes_in = |samples: i64| samples as usize * self.channels * size_of::<f32>();
        let skip = bytes_in(from.max(0) - self.position) as u64;
        io::copy(&mut self.input.by_ref().take(skip), &mut io::sink())?;
        self.position = to;

        let mut bytes = vec![0; bytes_in(to - from)];
        let mut filled = bytes_in((-from).max(0));
        while filled < bytes.len() {
            match self.input.read(&mut bytes[filled..])? {
                0 => break,
                n => filled += n,
            }
        }
        Ok(from_bytes(&bytes))
    }
}

/// Numbers from little-endian bytes, as piped by ffmpeg.
pub fn from_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

fn to_bytes(samples: &[f32]) -> Vec<u8> {
    samples.iter().flat_map(|s| s.to_le_bytes()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splice_is_exact_to_the_sample() {
        // A ramp makes every sample tell where it came from.
        let ramp: Vec<f32> = (0..48_000).map(|i| i as f32).collect();
        let keeps = [Span::new(0.0, 0.25), Span::new(0.5, 0.75), Span::new(0.9, 1.0)];
        let format = AudioFormat { rate: 48_000, channels: 1 };
        let mut out = vec![];
        splice(to_bytes(&ramp).as_slice(), &mut out, format, &keeps).unwrap();
        let out = from_bytes(&out);
        assert_eq!(out.len(), 12_000 + 12_000 + 4_800);
        assert_eq!(out[6_000], 6_000.0);
        assert_eq!(out[12_000 + 6_000], 24_000.0 + 6_000.0);
        assert_eq!(out[24_000 + 2_000], 43_200.0 + 2_000.0);
    }
}
