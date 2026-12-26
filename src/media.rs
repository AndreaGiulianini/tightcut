//! Everything that goes through the `ffmpeg` and `ffprobe` executables.

use crate::plan::Span;
use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

/// Samples per second in the audio given to the models.
pub const RATE: usize = 16_000;

pub struct Media {
    pub path: PathBuf,
    pub duration: f64,
    pub video: Option<Video>,
    /// Sample rate and channel count of the first audio track.
    pub audio: (u32, u32),
}

pub struct Video {
    pub codec: String,
    pub pixels: String,
    pub fps: f64,
}

impl Video {
    pub fn ten_bit(&self) -> bool {
        self.pixels.contains("p10") || self.pixels.contains("p010")
    }
}

/// Lowercase extension of a path, empty if there is none.
pub fn extension(path: &Path) -> String {
    path.extension().unwrap_or_default().to_string_lossy().to_lowercase()
}

pub fn ffmpeg() -> Command {
    let mut command = Command::new("ffmpeg");
    command.args(["-nostdin", "-hide_banner", "-loglevel", "error", "-y"]);
    command
}

/// Runs an ffmpeg command that encodes video, reporting the frames done.
pub fn encode(command: &mut Command, progress: impl Fn(u64)) -> Result<()> {
    let mut ffmpeg = Process::spawn(command.args(["-progress", "pipe:1"]).stdout(Stdio::piped()))?;
    for line in BufReader::new(ffmpeg.child.stdout.take().context("no pipe")?).lines() {
        if let Some(frame) = line?.strip_prefix("frame=") {
            progress(frame.trim().parse().unwrap_or(0));
        }
    }
    ffmpeg.finish()
}

/// Runs a command to the end and returns what it printed.
pub fn run(command: &mut Command) -> Result<Vec<u8>> {
    let mut process = Process::spawn(command.stdout(Stdio::piped()))?;
    let mut output = vec![];
    process.child.stdout.take().context("no pipe")?.read_to_end(&mut output)?;
    process.finish()?;
    Ok(output)
}

/// A running command. Its error messages go to a file, because a pipe that is
/// not being read fills up and stops the program.
struct Process {
    name: String,
    child: Child,
    errors: File,
}

impl Process {
    fn spawn(command: &mut Command) -> Result<Self> {
        let name = command.get_program().to_string_lossy().into_owned();
        let errors = tempfile::tempfile()?;
        let child = command
            .stderr(errors.try_clone()?)
            .spawn()
            .with_context(|| format!("cannot run {name}, is it installed?"))?;
        Ok(Self { name, child, errors })
    }

    /// Waits for the end; on failure the error carries the last messages.
    fn finish(mut self) -> Result<()> {
        if self.child.wait()?.success() {
            return Ok(());
        }
        let mut text = vec![];
        self.errors.rewind()?;
        self.errors.read_to_end(&mut text)?;
        let text = String::from_utf8_lossy(&text);
        let lines: Vec<&str> = text.trim().lines().collect();
        bail!("{} failed: {}", self.name, lines[lines.len().saturating_sub(8)..].join("\n"))
    }
}

impl Media {
    pub fn probe(path: &Path) -> Result<Self> {
        let entries = "format=duration:stream=codec_type,codec_name,pix_fmt,r_frame_rate,\
                       avg_frame_rate,sample_rate,channels:stream_disposition=attached_pic";
        let json = run(Command::new("ffprobe")
            .args(["-v", "error", "-of", "json", "-show_entries", entries])
            .arg(path))?;
        let json: Value = serde_json::from_slice(&json)?;
        let streams = json["streams"].as_array().map(Vec::as_slice).unwrap_or_default();
        let text = |v: &Value| v.as_str().unwrap_or_default().to_owned();
        let video = streams
            .iter()
            .find(|s| s["codec_type"] == "video" && s["disposition"]["attached_pic"] != 1)
            .map(|s| Video {
                codec: text(&s["codec_name"]),
                pixels: text(&s["pix_fmt"]),
                // The nominal rate is absurdly high in some variable-rate files.
                fps: ratio(&s["r_frame_rate"])
                    .filter(|fps| *fps <= 240.0)
                    .or(ratio(&s["avg_frame_rate"]))
                    .unwrap_or(30.0),
            });
        let audio = streams
            .iter()
            .find(|s| s["codec_type"] == "audio")
            .context("there is no audio track to listen to")?;
        Ok(Self {
            path: path.to_owned(),
            duration: text(&json["format"]["duration"]).parse().context("unknown duration")?,
            video,
            audio: (
                text(&audio["sample_rate"]).parse().context("unknown sample rate")?,
                // Surround mixes are folded down to stereo.
                audio["channels"].as_u64().unwrap_or(2).clamp(1, 2) as u32,
            ),
        })
    }

    /// The first audio track as raw samples, starting exactly at time zero.
    fn decode_audio(&self, rate: u32, channels: u32) -> Command {
        let mut command = ffmpeg();
        command
            .arg("-i")
            .arg(&self.path)
            .args(["-map", "0:a:0", "-af", "aresample=async=1:first_pts=0", "-f", "f32le"])
            .args(["-ar", &rate.to_string(), "-ac", &channels.to_string(), "pipe:1"])
            .stdout(Stdio::piped());
        command
    }

    /// The whole audio, mono, at [`RATE`].
    pub fn pcm(&self) -> Result<Vec<f32>> {
        Ok(samples(&run(&mut self.decode_audio(RATE as u32, 1))?))
    }

    /// Encodes the kept parts of the audio, one after the other, into `output`.
    pub fn splice_audio(&self, keeps: &[Span], output: &Path) -> Result<()> {
        let (rate, channels) = self.audio;
        let mut decoder = Process::spawn(&mut self.decode_audio(rate, channels))?;
        // Apple's encoder is the better one. Other formats get ffmpeg's default.
        let codec: &[&str] = match extension(output).as_str() {
            "mov" | "mp4" | "m4a" if cfg!(target_os = "macos") => &["-c:a", "aac_at"],
            "mov" | "mp4" | "m4a" => &["-c:a", "aac"],
            _ => &[],
        };
        let mut encoder = Process::spawn(
            ffmpeg()
                .args(["-f", "f32le", "-ar", &rate.to_string(), "-ac", &channels.to_string()])
                .args(["-i", "pipe:0"])
                .args(codec)
                .args(["-b:a", "192k"])
                .arg(output)
                .stdin(Stdio::piped()),
        )?;
        let source = decoder.child.stdout.take().context("no pipe")?;
        let mut source = BufReader::with_capacity(1 << 18, source);
        let sink = encoder.child.stdin.take().context("no pipe")?;
        let sink = BufWriter::with_capacity(1 << 18, sink);
        let spliced = splice(&mut source, sink, rate, channels as usize, keeps);
        // If the encoder failed, its own message says more than a broken pipe.
        encoder.finish()?;
        spliced?;
        // Read what follows the last span, so that the decoder can end too.
        std::io::copy(&mut source, &mut std::io::sink())?;
        decoder.finish()
    }
}

/// Little-endian bytes, as piped by ffmpeg, to numbers.
fn samples(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

fn ratio(json: &Value) -> Option<f64> {
    let (num, den) = json.as_str()?.split_once('/')?;
    let value = num.parse::<f64>().ok()? / den.parse::<f64>().ok()?;
    (value.is_finite() && value > 0.0).then_some(value)
}

/// Half the length of the crossfade that hides each joint, in seconds.
const FADE: f64 = 0.008;

/// Copies the kept spans of interleaved f32 audio, to the sample, crossfading
/// over the joints. The fade uses the sound just outside each span, so it does
/// not change the length of the result.
fn splice(
    mut input: impl Read,
    mut output: impl Write,
    rate: u32,
    channels: usize,
    keeps: &[Span],
) -> Result<()> {
    let width = channels * 4;
    let half = (FADE * rate as f64) as i64;
    let mut position = -half; // the source is preceded by silence
    let mut read = |from: i64, to: i64| -> Result<Vec<f32>> {
        let skip = from.max(0) - position.max(0);
        std::io::copy(&mut input.by_ref().take(skip as u64 * width as u64), &mut std::io::sink())?;
        position = to;
        // Missing samples, before the start or after the end, stay silent.
        let mut bytes = vec![0; (to - from) as usize * width];
        let mut filled = (-from).max(0) as usize * width;
        while filled < bytes.len() {
            match input.read(&mut bytes[filled..])? {
                0 => break,
                n => filled += n,
            }
        }
        Ok(samples(&bytes))
    };
    let mut write = |samples: &[f32]| -> Result<()> {
        let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        Ok(output.write_all(&bytes)?)
    };

    let fade = 2 * half as usize;
    let crossfade = |old: &[f32], new: &[f32]| -> Vec<f32> {
        (0..fade * channels)
            .map(|i| {
                let angle =
                    ((i / channels) as f32 + 0.5) / fade as f32 * std::f32::consts::FRAC_PI_2;
                old[i] * angle.cos() + new[i] * angle.sin()
            })
            .collect()
    };
    let silence = vec![0f32; fade * channels];
    let mut last = silence.clone();
    for (i, keep) in keeps.iter().enumerate() {
        let (from, to) =
            ((keep.start * rate as f64).round() as i64, (keep.end * rate as f64).round() as i64);
        let joint = crossfade(&last, &read(from - half, from + half)?);
        write(&joint[if i == 0 { half as usize * channels } else { 0 }..])?;
        let mut at = from + half;
        while at < to - half {
            let next = (at + rate as i64).min(to - half);
            write(&read(at, next)?)?;
            at = next;
        }
        last = read(to - half, to + half)?;
    }
    write(&crossfade(&last, &silence)[..half as usize * channels])?;
    output.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splice_is_exact_to_the_sample() {
        // A ramp makes every sample tell where it came from.
        let source: Vec<u8> = (0..48_000).flat_map(|i| (i as f32).to_le_bytes()).collect();
        let keeps = [Span::new(0.0, 0.25), Span::new(0.5, 0.75), Span::new(0.9, 1.0)];
        let mut out = vec![];
        splice(source.as_slice(), &mut out, 48_000, 1, &keeps).unwrap();
        let out = samples(&out);
        assert_eq!(out.len(), 12_000 + 12_000 + 4_800);
        assert_eq!(out[6_000], 6_000.0);
        assert_eq!(out[12_000 + 6_000], 24_000.0 + 6_000.0);
        assert_eq!(out[24_000 + 2_000], 43_200.0 + 2_000.0);
    }
}
