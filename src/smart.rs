//! Shortens a video without encoding it again: the original frames are copied, and
//! only those between a cut and the next keyframe are encoded. Much faster, and
//! most of the picture is untouched.

use crate::media::{extension, ffmpeg, run};
use crate::mp4::{self, Output, Sample, Track};
use crate::plan::frames;
use crate::render::{DECODE, Job};
use anyhow::{Context, Result, ensure};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

impl Job<'_> {
    /// Fails on the sources it cannot handle; [`Job::full`] handles them all.
    pub fn smart(&self, output: &Path) -> Result<()> {
        let (codec, pixels) = (self.video.codec.as_str(), self.video.pixels.as_str());
        ensure!(
            matches!(
                (codec, pixels),
                ("h264" | "hevc", "yuv420p" | "yuvj420p") | ("hevc", "yuv420p10le")
            ),
            "{codec} {pixels} video cannot be copied in part"
        );
        ensure!(
            matches!(extension(output).as_str(), "mp4" | "m4v" | "mov"),
            "only MP4 and MOV files can hold the result"
        );

        let (source, track) = self.source()?;
        let layout = Layout::new(&track);
        let ranges = frames(self.keeps, &layout.times);
        ensure!(!ranges.is_empty(), "nothing left to show");
        let pieces: Vec<Piece> = ranges.into_iter().flat_map(|r| layout.split(r)).collect();

        // Sound is described differently in the two formats.
        let quicktime = extension(output) == "mov";
        let audio = self.temp.join(if quicktime { "audio.mov" } else { "audio.mp4" });
        let fragments = thread::scope(|scope| {
            let sound = scope.spawn(|| self.media.splice_audio(self.keeps, &audio));
            let fragments = self.encode_fragments(&source, &layout, &pieces);
            sound.join().expect("audio thread panicked")?;
            fragments
        })?;

        let mut files = vec![source];
        let picture = assemble(&track, &layout, &pieces, &fragments, &mut files);
        let sound = Track::read(&audio, b"soun")?.context("cannot read the new audio")?;
        let sound = Output { files: vec![files.len(); sound.samples.len()], track: sound };
        files.push(audio);
        mp4::write(output, &files, &[picture, sound], |done, total| {
            self.ui.progress("writing", done, total);
        })
    }

    /// The video track to copy from, and the file it is in.
    fn source(&self) -> Result<(PathBuf, Track)> {
        let mut path = self.media.path.clone();
        let mut track = Track::read(&path, b"vide")?;
        if track.is_none() {
            // Another container: move the stream, untouched, into one we can read.
            path = self.temp.join("source.mp4");
            let mut remux = ffmpeg();
            remux.arg("-i").arg(&self.media.path).args(["-map", "0:v:0", "-c", "copy"]);
            run(remux.arg(&path))?;
            track = Track::read(&path, b"vide")?;
        }
        let mut track = track.context("cannot read the remuxed video")?;
        // If the picture starts later than the sound, show its first frame meanwhile.
        if let Some(first) = track.samples.iter_mut().min_by_key(|s| s.pts) {
            first.pts = first.pts.min(track.start);
        }
        Ok((path, track))
    }

    /// Encodes the pieces that cannot be copied, a few at a time. The result has
    /// an entry for each piece, empty for the copied ones.
    fn encode_fragments(
        &self,
        source: &Path,
        layout: &Layout,
        pieces: &[Piece],
    ) -> Result<Vec<Option<Fragment>>> {
        const WORKERS: usize = 4;
        let jobs: Vec<usize> = (0..pieces.len()).filter(|i| !pieces[*i].copy).collect();
        let (next, done) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let worker = || -> Result<Vec<(usize, Fragment)>> {
            let mut out = vec![];
            while let Some(&i) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                let path = self.temp.join(format!("{i}.mp4"));
                let fragment = self
                    .encode_fragment(source, layout, &pieces[i].frames, path)
                    // No point in going on: leave nothing for the other workers.
                    .inspect_err(|_| next.store(jobs.len(), Ordering::Relaxed))?;
                out.push((i, fragment));
                let done = done.fetch_add(1, Ordering::Relaxed) + 1;
                self.ui.progress("encoding", done as u64, jobs.len() as u64);
            }
            Ok(out)
        };
        let mut fragments: Vec<Option<Fragment>> = pieces.iter().map(|_| None).collect();
        thread::scope(|scope| {
            let workers: Vec<_> = (0..WORKERS).map(|_| scope.spawn(worker)).collect();
            for handle in workers {
                for (i, fragment) in handle.join().expect("encoding thread panicked")? {
                    fragments[i] = Some(fragment);
                }
            }
            Ok(fragments)
        })
    }

    fn encode_fragment(
        &self,
        source: &Path,
        layout: &Layout,
        frames: &Range<usize>,
        path: PathBuf,
    ) -> Result<Fragment> {
        let mut command = ffmpeg();
        // ffmpeg rounds edit lists to whole frames: use the times as they are stored.
        command.args(DECODE).args(["-noautorotate", "-ignore_editlist", "1"]);
        let mut skip = 0.0;
        if frames.start > 0 {
            // ffmpeg looks for the keyframe by decoding time, and would take one
            // that is shown after the frame we want. So seek earlier by as much as
            // the two times can differ, and skip the frames in excess. All of it a
            // little early, for rounding not to lose the first frame.
            skip = layout.delay;
            let seek = layout.origin + layout.times[frames.start] - skip - 0.001;
            command.args(["-seek_timestamp", "1", "-ss", &format!("{seek:.6}")]);
        }
        command.arg("-i").arg(source).args(["-map", "0:v:0", "-an", "-fps_mode", "passthrough"]);
        command.args(["-ss", &format!("{skip:.6}")]);
        command.args(self.encoder.options(self.video)).args(["-bf", "0"]);
        run(command.args(["-frames:v", &frames.len().to_string()]).arg(&path))?;
        let track = Track::read(&path, b"vide")?.context("cannot read a fragment")?;
        ensure!(track.samples.len() == frames.len(), "a fragment came out with the wrong length");
        Ok(Fragment { path, track })
    }
}

/// Consecutive frames, by presentation index.
#[derive(Debug, PartialEq)]
struct Piece {
    frames: Range<usize>,
    copy: bool,
}

/// The newly encoded frames of a piece, in the order they are shown.
struct Fragment {
    path: PathBuf,
    track: Track,
}

/// How the frames of a track are laid out, in presentation and decoding order.
struct Layout {
    /// Media time of the beginning of the movie, in seconds.
    origin: f64,
    /// How long before being shown a frame can be decoded, in seconds.
    delay: f64,
    /// Start of each frame in presentation order, in seconds, plus the final end.
    times: Vec<f64>,
    /// Presentation index -> decoding index.
    order: Vec<usize>,
    /// Decoding index -> presentation index.
    rank: Vec<usize>,
    /// Presentation indices of the keyframes a copy can begin from.
    keys: Vec<usize>,
    /// `clean[i]`: the first `i` frames shown are the first `i` decoded, so a
    /// copy can stop there without leaving out a frame that others refer to.
    clean: Vec<bool>,
}

impl Layout {
    fn new(track: &Track) -> Self {
        let samples = &track.samples;
        let mut order: Vec<usize> = (0..samples.len()).collect();
        order.sort_by_key(|i| samples[*i].pts);
        let mut rank = vec![0; samples.len()];
        for (shown, decoded) in order.iter().enumerate() {
            rank[*decoded] = shown;
        }

        let mut keys = vec![];
        let mut clean = vec![true];
        let mut seen = 0; // how far the frames decoded so far reach
        for (i, sample) in samples.iter().enumerate() {
            if sample.sync && seen <= rank[i] {
                keys.push(rank[i]);
            }
            seen = seen.max(rank[i] + 1);
            clean.push(seen == i + 1);
        }

        let seconds = |pts: i64| pts as f64 / track.timescale as f64;
        let mut times: Vec<f64> =
            order.iter().map(|i| seconds(samples[*i].pts - track.start)).collect();
        times.extend(order.last().map(|i| seconds(samples[*i].end() - track.start)));
        let early = samples.iter().map(|s| s.pts - s.dts);
        let delay = early.clone().max().unwrap_or(0) - early.min().unwrap_or(0);
        Self {
            origin: seconds(track.start),
            delay: seconds(delay),
            times,
            order,
            rank,
            keys,
            clean,
        }
    }

    /// Splits a range of frames into parts to copy and parts to encode.
    fn split(&self, range: Range<usize>) -> Vec<Piece> {
        /// Copying fewer frames than this saves nothing.
        const WORTH_COPYING: usize = 4;
        let key = self.keys.get(self.keys.partition_point(|k| *k < range.start));
        if let Some(&key) = key.filter(|k| **k < range.end) {
            let end = (key..=range.end).rev().find(|e| self.clean[*e]).unwrap_or(key);
            if end >= key + WORTH_COPYING {
                let parts = [
                    Piece { frames: range.start..key, copy: false },
                    Piece { frames: key..end, copy: true },
                    Piece { frames: end..range.end, copy: false },
                ];
                return parts.into_iter().filter(|p| !p.frames.is_empty()).collect();
            }
        }
        vec![Piece { frames: range, copy: false }]
    }
}

/// Lines up copied and encoded frames on a new timeline. The files with the
/// encoded ones are added to `files`, whose first is the source.
fn assemble(
    source: &Track,
    layout: &Layout,
    pieces: &[Piece],
    fragments: &[Option<Fragment>],
    files: &mut Vec<PathBuf>,
) -> Output {
    let mut entries: Vec<Vec<u8>> = source.entries.iter().map(|e| mp4::plain_entry(e)).collect();
    let mut samples: Vec<Sample> = vec![];
    let mut origin = vec![]; // the file each sample comes from
    let mut clock = 0; // end of the frames placed so far
    for (piece, fragment) in pieces.iter().zip(fragments) {
        // Every frame lasts as long as it did in the source, which may have a
        // variable frame rate: the whole piece just moves to a new time.
        let shown = |frame: usize| &source.samples[layout.order[frame]];
        let shift = clock - shown(piece.frames.start).pts;
        if let Some(Fragment { path, track }) = fragment {
            for (frame, sample) in piece.frames.clone().zip(&track.samples) {
                let entry = mp4::plain_entry(&track.entries[sample.entry as usize]);
                let known = entries.iter().position(|e| *e == entry);
                let index = known.unwrap_or(entries.len());
                if known.is_none() {
                    entries.push(entry);
                }
                let pts = shown(frame).pts + shift;
                samples.push(Sample { pts, entry: index as u32, ..sample.clone() });
                origin.push(files.len());
            }
            files.push(path.clone());
        } else {
            // From the keyframe to a clean end, in decoding order.
            for i in layout.order[piece.frames.start]..piece.frames.end {
                // Frames decoded after the keyframe but shown before it belong
                // to the part that was cut away or encoded again.
                if layout.rank[i] >= piece.frames.start {
                    let sample = &source.samples[i];
                    samples.push(Sample { pts: sample.pts + shift, ..sample.clone() });
                    origin.push(0);
                }
            }
        }
        let next = layout.order.get(piece.frames.end).map(|i| source.samples[*i].pts);
        clock = shift + next.unwrap_or(shown(piece.frames.end - 1).end());
    }

    // Decoding times are the presentation times in order, moved back just
    // enough for no frame to be shown before it is decoded.
    let mut dts: Vec<i64> = samples.iter().map(|s| s.pts).collect();
    dts.sort_unstable();
    let delay = samples.iter().zip(&dts).map(|(s, dts)| dts - s.pts).max().unwrap_or(0);
    for (i, sample) in samples.iter_mut().enumerate() {
        sample.dts = dts[i];
        sample.pts += delay;
        sample.duration = (dts.get(i + 1).unwrap_or(&clock) - dts[i]) as u32;
    }
    let track = Track { entries, samples, start: delay, end: delay + clock, ..source.clone() };
    Output { track, files: origin }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a layout from presentation ranks in decoding order; `keys` are
    /// decoding indices.
    fn layout(rank: &[usize], keys: &[usize]) -> Layout {
        let samples = rank.iter().enumerate().map(|(i, r)| Sample {
            offset: 0,
            size: 1,
            dts: i as i64,
            pts: *r as i64,
            duration: 1,
            sync: keys.contains(&i),
            entry: 0,
        });
        Layout::new(&Track {
            kind: *b"vide",
            timescale: 1,
            language: [0; 2],
            geometry: [0; 44],
            entries: vec![vec![0; 8]],
            samples: samples.collect(),
            start: 0,
            end: rank.len() as i64,
        })
    }

    fn describe(pieces: Vec<Piece>) -> Vec<(usize, usize, bool)> {
        pieces.into_iter().map(|p| (p.frames.start, p.frames.end, p.copy)).collect()
    }

    #[test]
    fn copies_from_keyframe_to_the_cut() {
        let layout = layout(&(0..30).collect::<Vec<_>>(), &[0, 10, 20]);
        assert_eq!(describe(layout.split(3..27)), [(3, 10, false), (10, 27, true)]);
        assert_eq!(describe(layout.split(10..20)), [(10, 20, true)]);
        assert_eq!(describe(layout.split(3..9)), [(3, 9, false)]);
        assert_eq!(describe(layout.split(3..12)), [(3, 12, false)]);
    }

    #[test]
    fn open_gop_stops_before_frames_that_need_the_next_keyframe() {
        // I0 P3 B1 B2 | I6 B4 B5 P9 B7 B8 | I12 B10 B11: 4 and 5 need 6.
        let layout = layout(&[0, 3, 1, 2, 6, 4, 5, 9, 7, 8, 12, 10, 11], &[0, 4, 10]);
        assert_eq!(layout.keys, [0, 6, 12]);
        assert_eq!(describe(layout.split(0..6)), [(0, 4, true), (4, 6, false)]);
        assert_eq!(describe(layout.split(5..12)), [(5, 6, false), (6, 10, true), (10, 12, false)]);
    }
}
