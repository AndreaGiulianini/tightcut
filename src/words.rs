//! Discourse markers ("cioè", "diciamo", "tipo"): real words, so finding them
//! takes a speech recogniser.

use crate::plan::Span;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::Path;
use transcribe_cpp::{Model, RunOptions, TimestampKind};

pub const DEFAULT: &str = "cioè,tipo,diciamo,praticamente,insomma,boh,ecco,appunto,comunque,allora";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Word {
    pub text: String,
    pub span: Span,
}

/// Transcribes `pcm` (16 kHz mono) with Parakeet, which detects the language.
pub fn transcribe(model: &Path, pcm: &[f32]) -> Result<Vec<Word>> {
    transcribe_cpp::disable_logging();
    let options = RunOptions { timestamps: TimestampKind::Token, ..Default::default() };
    let transcript = Model::load(model)?.session()?.run(pcm, &options)?;
    let seconds = |ms: i64| ms as f64 / 1000.0;
    Ok(transcript
        .words
        .into_iter()
        .map(|w| Word {
            text: w.text.trim().into(),
            span: Span::new(seconds(w.t0_ms), seconds(w.t1_ms)),
        })
        .collect())
}

/// The words of `list` that can go: only those next to a pause. In the middle of
/// a sentence they often mean something ("di questo tipo"), and a cut there
/// would be heard.
pub fn markers(words: &[Word], list: &str, pauses: &[Span]) -> Vec<Span> {
    /// The recogniser's times are rough, the edges of the pauses are not.
    const TOLERANCE: f64 = 0.15;
    let near = |a: f64, b: f64| (a - b).abs() < TOLERANCE;
    let list: Vec<String> = list.split(',').map(normalise).collect();
    let mut out = vec![];
    for word in words.iter().filter(|w| list.contains(&normalise(&w.text))) {
        let before = pauses.iter().find(|p| near(p.end, word.span.start));
        let after = pauses.iter().find(|p| near(p.start, word.span.end));
        let start = before.map_or(word.span.start, |p| p.end);
        let end = after.map_or(word.span.end, |p| p.start);
        if (before.is_some() || after.is_some()) && start < end {
            out.push(Span::new(start, end));
        }
    }
    out
}

fn normalise(word: &str) -> String {
    word.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_markers_next_to_a_pause_go() {
        let word = |text: &str, start, end| Word { text: text.into(), span: Span::new(start, end) };
        let words = [
            word("questo", 0.0, 0.4),
            word("tipo.", 0.4, 0.8),
            word("Cioè,", 1.6, 2.0),
            word("sì", 2.0, 2.2),
        ];
        let pauses = [Span::new(1.0, 1.55)];
        assert_eq!(markers(&words, "cioè, tipo", &pauses), [Span::new(1.55, 2.0)]);
    }
}
