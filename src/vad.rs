//! Finds the pauses: Silero VAD v6.3 decides where nobody is speaking, the
//! signal level settles where exactly the sound stops.

use crate::media::RATE;
use crate::plan::Span;
use anyhow::Result;
use tract_onnx::prelude::*;

/// MIT licensed, https://github.com/snakers4/silero-vad (16 kHz export).
const MODEL: &[u8] = include_bytes!("../assets/silero_vad_v6.3.onnx");

const CHUNK: usize = 512;
const CONTEXT: usize = 64;
const CHUNK_SECONDS: f64 = CHUNK as f64 / RATE as f64;

/// Speech starts above the first threshold and lasts until the second.
const SPEECH_ON: f32 = 0.5;
const SPEECH_OFF: f32 = 0.35;
/// Shorter pauses are part of normal articulation.
const MIN_PAUSE: f64 = 0.096;
/// Shorter bursts of "speech" inside a pause are lip smacks and breaths.
const MIN_SPEECH: f64 = 0.09;

/// Pauses in `pcm` (16 kHz mono), in order.
pub fn pauses(pcm: &[f32]) -> Result<Vec<Span>> {
    let speech = speech(&probabilities(pcm)?);
    let level = Level::new(pcm, &speech);
    let duration = pcm.len() as f64 / RATE as f64;
    let mut out = vec![];
    let mut cursor = 0.0;
    for span in speech.iter().chain([&Span::new(duration, duration)]) {
        if span.start > cursor {
            level.quiet_parts(Span::new(cursor, span.start), &mut out);
        }
        cursor = span.end;
    }
    out.retain(|p| p.len() >= MIN_PAUSE);
    Ok(out)
}

/// Speech probability of each 32 ms chunk.
fn probabilities(pcm: &[f32]) -> Result<Vec<f32>> {
    let model = tract_onnx::onnx()
        .model_for_read(&mut &*MODEL)?
        .with_input_fact(0, f32::fact([1, CONTEXT + CHUNK]).into())?
        .with_input_fact(1, f32::fact([2, 1, 128]).into())?
        .with_input_fact(2, i64::scalar_fact().into())?
        .into_optimized()?
        .into_runnable()?;
    let rate = tensor0(RATE as i64);
    let mut state = Tensor::zero::<f32>(&[2, 1, 128])?;
    let mut input = vec![0f32; CONTEXT + CHUNK];
    let mut out = Vec::with_capacity(pcm.len() / CHUNK + 1);
    for chunk in pcm.chunks(CHUNK) {
        input.copy_within(CHUNK.., 0);
        input[CONTEXT..CONTEXT + chunk.len()].copy_from_slice(chunk);
        input[CONTEXT + chunk.len()..].fill(0.0);
        let x = Tensor::from_shape(&[1, CONTEXT + CHUNK], &input)?;
        let mut result = model.run(tvec!(x.into(), state.into(), rate.clone().into()))?;
        state = result.remove(1).into_tensor();
        out.push(result[0].try_as_plain_ram()?.as_slice::<f32>()?[0]);
    }
    Ok(out)
}

fn speech(probs: &[f32]) -> Vec<Span> {
    let mut out: Vec<Span> = vec![];
    let mut start = None;
    for (i, p) in probs.iter().chain([&0.0]).enumerate() {
        let t = i as f64 * CHUNK_SECONDS;
        match start {
            None if *p >= SPEECH_ON => start = Some(t),
            Some(from) if *p < SPEECH_OFF => {
                start = None;
                match out.last_mut() {
                    Some(last) if from - last.end < MIN_PAUSE => last.end = t,
                    _ => out.push(Span::new(from, t)),
                }
            }
            _ => {}
        }
    }
    out.retain(|s| s.len() >= MIN_SPEECH);
    out
}

/// Level of the signal every 10 ms, with the bass rolled off so that hum and
/// table bumps do not count as sound.
struct Level {
    db: Vec<f32>,
    /// Halfway (in dB) between the room and the voices.
    threshold: f32,
}

impl Level {
    const HOP: usize = RATE / 100;
    /// A loud stretch this long is not a pause even if it is not speech:
    /// laughter, applause, music.
    const MIN_SOUND: usize = 25;
    /// Dips up to this long do not interrupt a loud stretch.
    const MAX_DIP: usize = 5;

    fn new(pcm: &[f32], speech: &[Span]) -> Self {
        let db: Vec<f32> = (0..pcm.len() / Self::HOP)
            .map(|i| {
                let from = (i * Self::HOP).max(1);
                let energy: f32 =
                    (from..(i + 1) * Self::HOP).map(|n| (pcm[n] - 0.97 * pcm[n - 1]).powi(2)).sum();
                10.0 * (energy / Self::HOP as f32 + 1e-12).log10()
            })
            .collect();
        let percentile = |mut values: Vec<f32>, q: f64| {
            values.sort_by(f32::total_cmp);
            values.get((values.len() as f64 * q) as usize).copied().unwrap_or(0.0)
        };
        let voices = speech.iter().flat_map(|s| &db[Self::range(*s, db.len())]).copied().collect();
        let threshold = (percentile(voices, 0.5) + percentile(db.clone(), 0.05)) / 2.0;
        Self { db, threshold }
    }

    fn range(span: Span, len: usize) -> std::ops::Range<usize> {
        let index = |t: f64| ((t * 100.0).round() as usize).min(len);
        index(span.start)..index(span.end)
    }

    /// Splits a stretch without speech around the sounds worth keeping: whatever
    /// runs on from the words next to it, and anything loud and long.
    fn quiet_parts(&self, gap: Span, out: &mut Vec<Span>) {
        let range = Self::range(gap, self.db.len());
        let mut cursor = range.start;
        let mut i = range.start;
        while i < range.end {
            if self.db[i] < self.threshold {
                i += 1;
                continue;
            }
            let from = i;
            let mut to = from + 1; // end of the loud stretch, dips included
            i = to;
            while i < range.end && i - to < Self::MAX_DIP {
                if self.db[i] >= self.threshold {
                    to = i + 1;
                }
                i += 1;
            }
            // At the very start or end of the file there is no word to belong to.
            let touches_word =
                (from == range.start && from > 0) || (to == range.end && to < self.db.len());
            if touches_word || to - from >= Self::MIN_SOUND {
                out.push(Span::new(cursor as f64 / 100.0, from as f64 / 100.0));
                cursor = to;
            }
        }
        out.push(Span::new(cursor as f64 / 100.0, range.end as f64 / 100.0));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_is_one_pause() {
        let pauses = pauses(&vec![0.0; RATE * 3]).unwrap();
        assert_eq!(pauses.len(), 1);
        assert!((pauses[0].len() - 3.0).abs() < 0.02);
    }

    #[test]
    fn short_dips_do_not_split_speech() {
        let mut probs = vec![0.9; 40];
        probs[10] = 0.1; // 32 ms
        probs[20..26].fill(0.1); // 192 ms
        let speech = speech(&probs);
        assert_eq!(speech.len(), 2);
        assert!((speech[1].start - speech[0].end - 0.192).abs() < 1e-9);
    }

    #[test]
    fn laughter_survives_but_clicks_do_not() {
        let mut db = vec![-70.0; 300];
        db[100..160].fill(-20.0); // 0.6 s of laughter
        db[220..224].fill(-20.0); // 40 ms click
        let level = Level { db, threshold: -45.0 };
        let mut out = vec![];
        level.quiet_parts(Span::new(0.5, 2.8), &mut out);
        assert_eq!(out, [Span::new(0.5, 1.0), Span::new(1.6, 2.8)]);
    }
}
