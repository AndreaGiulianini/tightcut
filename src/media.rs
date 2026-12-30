//! Everything that goes through the `ffmpeg` and `ffprobe` executables.

use crate::plan::Span;
use crate::splice;
use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Read, Seek};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

/// Samples per second in the audio given to the models.
pub const RATE: usize = 16_000;

pub struct Media {
    pub path: PathBuf,
    pub duration: f64,
    pub video: Option<Video>,
    pub audio: AudioFormat,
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

    /// Whether to encode in HEVC: H.264 encoders are mostly limited to 8 bits.
    pub fn needs_hevc(&self) -> bool {
        self.codec == "hevc" || self.ten_bit()
    }
}

#[derive(Clone, Copy)]
pub struct AudioFormat {
    /// Samples per second.
    pub rate: u32,
    pub channels: u32,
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
            audio: AudioFormat {
                rate: text(&audio["sample_rate"]).parse().context("unknown sample rate")?,
                // Surround mixes are folded down to stereo.
                channels: audio["channels"].as_u64().unwrap_or(2).clamp(1, 2) as u32,
            },
        })
    }

    /// The first audio track as raw samples, starting exactly at time zero.
    fn decode_audio(&self, format: AudioFormat) -> Command {
        let mut command = ffmpeg();
        command
            .arg("-i")
            .arg(&self.path)
            .args(["-map", "0:a:0", "-af", "aresample=async=1:first_pts=0"])
            .args(raw(format))
            .arg("pipe:1")
            .stdout(Stdio::piped());
        command
    }

    /// The whole audio, mono, at [`RATE`].
    pub fn pcm(&self) -> Result<Vec<f32>> {
        let format = AudioFormat { rate: RATE as u32, channels: 1 };
        Ok(splice::from_bytes(&run(&mut self.decode_audio(format))?))
    }

    /// Encodes the kept parts of the audio, one after the other, into `output`.
    pub fn splice_audio(&self, keeps: &[Span], output: &Path) -> Result<()> {
        let mut format = self.audio;
        let mut codec: &[&str] = &[]; // ffmpeg's default for the file type
        if matches!(extension(output).as_str(), "mov" | "mp4" | "m4a") {
            // Apple's encoder is the better one, but stops at 48 kHz.
            codec = if cfg!(target_os = "macos") { &["-c:a", "aac_at"] } else { &["-c:a", "aac"] };
            format.rate = format.rate.min(48_000);
        }
        let mut decoder = Process::spawn(&mut self.decode_audio(format))?;
        let mut encoder = Process::spawn(
            ffmpeg()
                .args(raw(format))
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
        let spliced = splice::splice(&mut source, sink, format, keeps);
        // If the encoder failed, its own message says more than a broken pipe.
        encoder.finish()?;
        spliced?;
        // Read what follows the last span, so that the decoder can end too.
        io::copy(&mut source, &mut io::sink())?;
        decoder.finish()
    }
}

/// ffmpeg options for the audio we exchange with it, which has no header.
fn raw(format: AudioFormat) -> [String; 6] {
    let AudioFormat { rate, channels } = format;
    ["-f", "f32le", "-ar", &rate.to_string(), "-ac", &channels.to_string()].map(String::from)
}

fn ratio(json: &Value) -> Option<f64> {
    let (num, den) = json.as_str()?.split_once('/')?;
    let value = num.parse::<f64>().ok()? / den.parse::<f64>().ok()?;
    (value.is_finite() && value > 0.0).then_some(value)
}
