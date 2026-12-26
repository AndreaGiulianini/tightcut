//! Builds the shortened file.

use crate::media::{Media, Video, encode, extension, ffmpeg, run};
use crate::mp4::{self, Output, Sample, Track};
use crate::plan::{Span, frames};
use anyhow::{Context, Result, bail, ensure};
use clap::ValueEnum;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Encoder {
    /// The hardware encoder if there is one, otherwise software.
    Auto,
    /// Apple hardware encoder.
    Videotoolbox,
    /// NVIDIA hardware encoder.
    Nvenc,
    /// x264 / x265.
    Software,
}

impl Encoder {
    pub fn resolve(self) -> Self {
        match self {
            Self::Auto if cfg!(target_os = "macos") => Self::Videotoolbox,
            Self::Auto if Command::new("nvidia-smi").output().is_ok_and(|o| o.status.success()) => {
                Self::Nvenc
            }
            Self::Auto => Self::Software,
            chosen => chosen,
        }
    }

    /// ffmpeg options for a constant, visually transparent quality.
    fn options(self, hevc: bool, ten_bit: bool) -> Vec<&'static str> {
        let mut options = match (self, hevc) {
            (Self::Videotoolbox, false) => vec!["-c:v", "h264_videotoolbox", "-q:v", "65"],
            (Self::Videotoolbox, true) => vec!["-c:v", "hevc_videotoolbox", "-q:v", "65"],
            (Self::Nvenc, false) => vec!["-c:v", "h264_nvenc", "-cq", "20", "-preset", "p5"],
            (Self::Nvenc, true) => vec!["-c:v", "hevc_nvenc", "-cq", "22", "-preset", "p5"],
            (_, false) => vec!["-c:v", "libx264", "-crf", "18", "-preset", "veryfast"],
            (_, true) => vec!["-c:v", "libx265", "-crf", "20", "-preset", "veryfast"],
        };
        if hevc {
            options.extend(["-tag:v", "hvc1"]);
            if ten_bit {
                let format = if self == Self::Software { "yuv420p10le" } else { "p010le" };
                options.extend(["-profile:v", "main10", "-pix_fmt", format]);
            }
        } else {
            options.extend(["-pix_fmt", "yuv420p"]);
        }
        options
    }
}

/// Hardware decoding is only worth asking for where it always works.
const DECODE: &[&str] = if cfg!(target_os = "macos") { &["-hwaccel", "videotoolbox"] } else { &[] };

/// Encodes every kept frame again. Works with anything ffmpeg can read.
pub fn full(
    media: &Media,
    video: &Video,
    keeps: &[Span],
    output: &Path,
    encoder: Encoder,
    progress: impl Fn(&str, u64, u64),
) -> Result<()> {
    let temp = temp_dir(output)?;
    let audio = temp.path().join("audio.mov");
    media.splice_audio(keeps, &audio)?;

    let fps = video.fps;
    let count = (media.duration * fps).ceil() as usize;
    let times: Vec<f64> = (0..=count).map(|i| i as f64 / fps).collect();
    let ranges = frames(keeps, &times);
    ensure!(!ranges.is_empty(), "nothing left to show");
    let total = ranges.iter().map(|r| r.len() as u64).sum();
    let filter = format!("fps={fps}:start_time=0,select='{}',setpts=N/({fps}*TB)", select(&ranges));
    // H.264 encoders are mostly limited to 8 bits.
    let hevc = video.codec == "hevc" || video.ten_bit();
    let mut command = ffmpeg();
    command.args(DECODE).arg("-i").arg(&media.path).arg("-i").arg(&audio);
    command.args(["-map", "0:v:0", "-map", "1:a", "-c:a", "copy", "-vf", &filter]);
    command.args(encoder.options(hevc, video.ten_bit())).args(["-movflags", "+faststart"]);
    encode(command.arg(output), |done| progress("encoding", done, total))
}

/// An ffmpeg expression that is true for the frames in `ranges`, written as a
/// binary search because it is evaluated for every frame of the source.
fn select(ranges: &[Range<usize>]) -> String {
    match ranges {
        [] => "0".into(),
        [one] => format!("between(n,{},{})", one.start, one.end - 1),
        _ => {
            let (left, right) = ranges.split_at(ranges.len() / 2);
            format!("if(lt(n,{}),{},{})", right[0].start, select(left), select(right))
        }
    }
}

/// Copies the original frames wherever possible and encodes only those between
/// a cut and the next keyframe: much faster, and most of the picture is
/// untouched. Fails on sources it cannot handle; [`full`] handles them all.
pub fn smart(
    media: &Media,
    video: &Video,
    keeps: &[Span],
    output: &Path,
    encoder: Encoder,
    progress: impl Fn(&str, u64, u64) + Sync,
) -> Result<()> {
    let hevc = match (video.codec.as_str(), video.pixels.as_str()) {
        ("h264", "yuv420p" | "yuvj420p") => false,
        ("hevc", "yuv420p" | "yuvj420p" | "yuv420p10le") => true,
        (codec, pixels) => bail!("{codec} {pixels} video cannot be copied in part"),
    };
    ensure!(
        matches!(extension(output).as_str(), "mp4" | "m4v" | "mov"),
        "only MP4 and MOV files can hold the result"
    );
    let temp = temp_dir(output)?;

    let mut source = media.path.clone();
    let mut track = match Track::read(&source, b"vide")? {
        Some(track) => track,
        // Another container: move the stream, untouched, into one we can read.
        None => {
            source = temp.path().join("source.mp4");
            let mut remux = ffmpeg();
            remux.arg("-i").arg(&media.path).args(["-map", "0:v:0", "-c", "copy"]);
            run(remux.arg(&source))?;
            Track::read(&source, b"vide")?.context("cannot read the remuxed video")?
        }
    };
    // If the picture starts later than the sound, show its first frame meanwhile.
    if let Some(first) = track.samples.iter_mut().min_by_key(|s| s.pts) {
        first.pts = first.pts.min(track.start);
    }
    let layout = Layout::new(&track);
    let ranges = frames(keeps, &layout.times);
    ensure!(!ranges.is_empty(), "nothing left to show");
    let pieces: Vec<Piece> = ranges.iter().flat_map(|r| layout.split(r.clone())).collect();

    // Sound is described differently in the two formats.
    let quicktime = extension(output) == "mov";
    let audio = temp.path().join(if quicktime { "audio.mov" } else { "audio.mp4" });
    let fragments = thread::scope(|scope| {
        let sound = scope.spawn(|| media.splice_audio(keeps, &audio));
        let fragments = encode_fragments(
            &source,
            &layout,
            &pieces,
            temp.path(),
            |fragment| {
                let options = encoder.options(hevc, video.ten_bit());
                fragment.args(options).args(["-bf", "0"]);
            },
            &progress,
        );
        sound.join().expect("audio thread panicked")?;
        fragments
    })?;

    let mut files = vec![source];
    let picture = assemble(&track, &layout, &pieces, &fragments, &mut files);
    let sound = Track::read(&audio, b"soun")?.context("cannot read the new audio")?;
    let sound = Output { files: vec![files.len(); sound.samples.len()], track: sound };
    files.push(audio);
    let tracks = [picture, sound];
    let total = tracks.iter().flat_map(|t| &t.track.samples).map(|s| s.size as u64).sum();
    mp4::write(output, &files, &tracks, |done| progress("writing", done, total))
}

/// Next to the output: temporary files can be as large as the source.
fn temp_dir(output: &Path) -> Result<tempfile::TempDir> {
    let parent = output.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    tempfile::Builder::new()
        .prefix(".tightcut-")
        .tempdir_in(parent)
        .with_context(|| format!("cannot write in {}", parent.display()))
}

/// How the frames of a track are laid out, in presentation and decoding order.
struct Layout {
    /// Media time of the beginning of the movie, in seconds.
    origin: f64,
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
        let seconds = |pts: i64| (pts - track.start) as f64 / track.timescale as f64;
        let mut times: Vec<f64> = order.iter().map(|i| seconds(samples[*i].pts)).collect();
        times.extend(order.last().map(|i| seconds(samples[*i].pts + samples[*i].duration as i64)));
        let origin = track.start as f64 / track.timescale as f64;
        Self { origin, times, order, rank, keys, clean }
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

/// Consecutive frames, by presentation index.
#[derive(Clone, Debug, PartialEq)]
struct Piece {
    frames: Range<usize>,
    copy: bool,
}

/// Encodes the pieces that cannot be copied, a few at a time. The result has an
/// entry for each piece, empty for the copied ones.
fn encode_fragments(
    source: &Path,
    layout: &Layout,
    pieces: &[Piece],
    temp: &Path,
    options: impl Fn(&mut Command) + Sync,
    progress: &(impl Fn(&str, u64, u64) + Sync),
) -> Result<Vec<Option<(PathBuf, Track)>>> {
    const WORKERS: usize = 4;
    let jobs: Vec<usize> = (0..pieces.len()).filter(|i| !pieces[*i].copy).collect();
    let (next, done) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let encode = |i: usize| -> Result<(PathBuf, Track)> {
        let frames = &pieces[i].frames;
        let path = temp.join(format!("{i}.mp4"));
        let mut command = ffmpeg();
        command.arg("-noautorotate").args(DECODE);
        // ffmpeg rounds edit lists to whole frames, so ask for the times as they
        // are stored, a little early so that rounding cannot skip the frame.
        command.args(["-ignore_editlist", "1"]);
        if frames.start > 0 {
            let seek = format!("{:.6}", layout.origin + layout.times[frames.start] - 0.001);
            command.args(["-seek_timestamp", "1", "-ss", &seek]);
        }
        command.arg("-i").arg(source).args(["-map", "0:v:0", "-an", "-fps_mode", "passthrough"]);
        options(&mut command);
        run(command.args(["-frames:v", &frames.len().to_string()]).arg(&path))?;
        let track = Track::read(&path, b"vide")?.context("cannot read a fragment")?;
        ensure!(track.samples.len() == frames.len(), "a fragment came out with the wrong length");
        progress("encoding", done.fetch_add(1, Ordering::Relaxed) as u64 + 1, jobs.len() as u64);
        Ok((path, track))
    };
    let worker = || -> Result<Vec<(usize, (PathBuf, Track))>> {
        let mut out = vec![];
        while let Some(i) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
            out.push((*i, encode(*i).inspect_err(|_| next.store(jobs.len(), Ordering::Relaxed))?));
        }
        Ok(out)
    };
    let mut fragments = vec![None; pieces.len()];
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

/// Lines up copied and encoded frames on a new timeline.
fn assemble(
    source: &Track,
    layout: &Layout,
    pieces: &[Piece],
    fragments: &[Option<(PathBuf, Track)>],
    files: &mut Vec<PathBuf>,
) -> Output {
    let mut entries: Vec<Vec<u8>> = source.entries.iter().map(|e| mp4::plain_entry(e)).collect();
    let mut samples: Vec<Sample> = vec![];
    let mut origin = vec![];
    let mut clock = 0; // end of the frames placed so far
    for (piece, fragment) in pieces.iter().zip(fragments) {
        // New presentation time of each frame. Every frame lasts as long as it
        // did in the source, which may have a variable frame rate.
        let pts = |frame: usize| source.samples[layout.order[frame]].pts;
        let first = pts(piece.frames.start);
        if let Some((path, track)) = fragment {
            for (frame, sample) in piece.frames.clone().zip(&track.samples) {
                let entry = mp4::plain_entry(&track.entries[sample.entry as usize]);
                let index = entries.iter().position(|e| *e == entry).unwrap_or_else(|| {
                    entries.push(entry.clone());
                    entries.len() - 1
                });
                let pts = clock + pts(frame) - first;
                samples.push(Sample { pts, entry: index as u32, ..sample.clone() });
                origin.push(files.len());
            }
            files.push(path.clone());
        } else {
            for i in layout.order[piece.frames.start]..piece.frames.end {
                // Frames decoded after the keyframe but shown before it belong
                // to the part that was cut away or encoded again.
                if layout.rank[i] >= piece.frames.start {
                    let pts = clock + source.samples[i].pts - first;
                    samples.push(Sample { pts, ..source.samples[i].clone() });
                    origin.push(0);
                }
            }
        }
        let last = &source.samples[layout.order[piece.frames.end - 1]];
        let end = layout.order.get(piece.frames.end).map(|i| source.samples[*i].pts);
        clock += end.unwrap_or(last.pts + last.duration as i64) - first;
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

    #[test]
    fn selection_covers_exactly_the_ranges() {
        assert_eq!(select(&[0..5, 9..10]), "if(lt(n,9),between(n,0,4),between(n,9,9))");
    }
}
