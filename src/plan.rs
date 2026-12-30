//! Decides what to cut. Pure arithmetic on time spans, no audio or video here.

use serde::{Deserialize, Serialize};

/// A stretch of the source, in seconds.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Span {
    pub start: f64,
    pub end: f64,
}

impl Span {
    pub fn new(start: f64, end: f64) -> Self {
        Self { start, end }
    }

    pub fn len(&self) -> f64 {
        self.end - self.start
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Reason {
    Silence,
    Filler,
    Marker,
}

impl Reason {
    pub fn name(self) -> &'static str {
        match self {
            Self::Silence => "silence",
            Self::Filler => "filler",
            Self::Marker => "marker",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Cut {
    #[serde(flatten)]
    pub span: Span,
    pub reason: Reason,
}

pub struct Settings {
    /// Pauses longer than this are shortened.
    pub max_silence: f64,
    /// Silence left on each side of a cut.
    pub pad: f64,
}

/// Neighbouring pauses and fillers closer than this are one interruption.
const JOIN: f64 = 0.06;
/// Shorter cuts are not worth a jump in the picture.
const MIN_CUT: f64 = 0.08;

/// Turns pauses, fillers and discourse markers into the list of cuts.
///
/// A pause is cut only when it exceeds `max_silence`. A filler is cut together
/// with the pauses around it, however short: "so (ehm) we" must not become a
/// hole with the filler's silences on both sides.
pub fn cuts(pauses: &[Span], fillers: &[Span], markers: &[Span], settings: &Settings) -> Vec<Cut> {
    let tag = |reason| move |span: &Span| Cut { span: *span, reason };
    let mut parts: Vec<Cut> = pauses.iter().map(tag(Reason::Silence)).collect();
    parts.extend(fillers.iter().map(tag(Reason::Filler)));
    parts.extend(markers.iter().map(tag(Reason::Marker)));
    parts.sort_by(|a, b| a.span.start.total_cmp(&b.span.start));

    let mut out = vec![];
    let mut rest = parts.as_slice();
    while let Some(first) = rest.first() {
        let mut end = first.span.end;
        let mut count = 1;
        while count < rest.len() && rest[count].span.start <= end + JOIN {
            end = end.max(rest[count].span.end);
            count += 1;
        }
        let (group, tail) = rest.split_at(count);
        rest = tail;
        out.extend(cut_group(group, Span::new(first.span.start, end), settings));
    }
    out
}

fn cut_group(group: &[Cut], whole: Span, settings: &Settings) -> Option<Cut> {
    let reason = [Reason::Marker, Reason::Filler]
        .into_iter()
        .find(|r| group.iter().any(|part| part.reason == *r));
    let Some(reason) = reason else {
        let span = Span::new(whole.start + settings.pad, whole.end - settings.pad);
        return (whole.len() > settings.max_silence && span.len() >= MIN_CUT)
            .then_some(Cut { span, reason: Reason::Silence });
    };
    // Silence available before the first and after the last removed sound.
    let sounds = || group.iter().filter(|part| part.reason != Reason::Silence);
    let first = sounds().map(|p| p.span.start).fold(f64::MAX, f64::min);
    let last = sounds().map(|p| p.span.end).fold(0.0, f64::max);
    let (before, after) = ((first - whole.start).max(0.0), (whole.end - last).max(0.0));
    // Leave two pads of silence in all; if one side is short the other gives more.
    let budget = 2.0 * settings.pad;
    let left = before.min(settings.pad.max(budget - after));
    let right = after.min(budget - left);
    let span = Span::new(whole.start + left, whole.end - right);
    (span.len() >= MIN_CUT).then_some(Cut { span, reason })
}

/// The parts of `[0, duration]` that survive the cuts.
pub fn keeps(cuts: &[Cut], duration: f64) -> Vec<Span> {
    /// Anything shorter between two cuts is a click, not speech.
    const MIN_KEEP: f64 = 0.05;
    let mut out = vec![];
    let mut cursor = 0.0;
    for cut in cuts {
        if cut.span.start - cursor >= MIN_KEEP {
            out.push(Span::new(cursor, cut.span.start));
        }
        cursor = cut.span.end.max(cursor);
    }
    if duration - cursor >= MIN_KEEP {
        out.push(Span::new(cursor, duration));
    }
    out
}

/// Picks the video frames to show for each kept span, as index ranges into
/// `times`: the start of every frame followed by the end of the last one.
///
/// Audio is cut to the sample but video can only change on a frame, so each cut
/// is off by up to half a frame. The error is carried into the next span
/// instead of being added up, which keeps picture and sound together.
pub fn frames(keeps: &[Span], times: &[f64]) -> Vec<std::ops::Range<usize>> {
    let nearest = |t: f64| {
        let i = times.partition_point(|x| *x < t);
        if i > 0 && (i == times.len() || t - times[i - 1] <= times[i] - t) { i - 1 } else { i }
    };
    let mut out: Vec<std::ops::Range<usize>> = vec![];
    let (mut sound, mut picture) = (0.0, 0.0);
    for keep in keeps {
        let floor = out.last().map_or(0, |r| r.end);
        let from = nearest(keep.start + picture - sound).max(floor);
        sound += keep.len();
        if from + 1 >= times.len() {
            break;
        }
        let to = nearest(times[from] + sound - picture);
        if to > from {
            picture += times[to] - times[from];
            out.push(from..to);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const SETTINGS: Settings = Settings { max_silence: 0.5, pad: 0.1 };

    fn spans(cuts: &[Cut]) -> Vec<(f64, f64)> {
        let round = |x: f64| (x * 1000.0).round() / 1000.0;
        cuts.iter().map(|c| (round(c.span.start), round(c.span.end))).collect()
    }

    #[test]
    fn only_long_pauses_are_cut() {
        let pauses = [Span::new(1.0, 1.4), Span::new(3.0, 4.0)];
        assert_eq!(spans(&cuts(&pauses, &[], &[], &SETTINGS)), [(3.1, 3.9)]);
    }

    #[test]
    fn filler_takes_its_short_pauses_with_it() {
        let pauses = [Span::new(1.0, 1.3), Span::new(1.7, 2.0)];
        let cut = cuts(&pauses, &[Span::new(1.3, 1.7)], &[], &SETTINGS);
        assert_eq!(spans(&cut), [(1.1, 1.9)]);
        assert_eq!(cut[0].reason, Reason::Filler);
    }

    #[test]
    fn filler_between_words_is_cut_to_its_edges() {
        assert_eq!(spans(&cuts(&[], &[Span::new(1.3, 1.7)], &[], &SETTINGS)), [(1.3, 1.7)]);
    }

    #[test]
    fn one_sided_pause_gives_all_the_breathing_room() {
        let cut = cuts(&[Span::new(1.7, 2.2)], &[Span::new(1.3, 1.7)], &[], &SETTINGS);
        assert_eq!(spans(&cut), [(1.3, 2.0)]);
    }

    #[test]
    fn keeps_are_the_complement_of_cuts() {
        let cuts = cuts(&[Span::new(0.0, 1.0), Span::new(3.0, 4.0)], &[], &[], &SETTINGS);
        let keeps = keeps(&cuts, 5.0);
        let total: f64 = keeps.iter().chain(cuts.iter().map(|c| &c.span)).map(Span::len).sum();
        assert!((total - 5.0).abs() < 1e-9, "{keeps:?}");
    }

    #[test]
    fn picture_never_drifts_from_sound() {
        let times: Vec<f64> = (0..=24_000).map(|i| i as f64 / 24.0).collect();
        let keeps: Vec<Span> =
            (0..300).map(|i| Span::new(i as f64 * 3.0, i as f64 * 3.0 + 1.013)).collect();
        let ranges = frames(&keeps, &times);
        assert_eq!(ranges.len(), keeps.len());
        let (mut sound, mut picture) = (0.0, 0.0);
        for (keep, range) in keeps.iter().zip(&ranges) {
            // Source time on screen versus source time heard, at the cut.
            let offset = (times[range.start] - picture) - (keep.start - sound);
            assert!(offset.abs() <= 0.022, "{offset}");
            sound += keep.len();
            picture += times[range.end] - times[range.start];
            assert!((sound - picture).abs() <= 0.022);
        }
    }
}
