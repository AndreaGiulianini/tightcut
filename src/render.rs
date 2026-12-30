//! Builds the shortened file.

use crate::encoder::Encoder;
use crate::media::{Media, Video, encode, extension, ffmpeg};
use crate::plan::{Span, frames};
use crate::temp;
use crate::ui::Ui;
use anyhow::{Context, Result, ensure};
use std::fs;
use std::ops::Range;
use std::path::Path;

/// Hardware decoding is only worth asking for where it always works.
pub const DECODE: &[&str] =
    if cfg!(target_os = "macos") { &["-hwaccel", "videotoolbox"] } else { &[] };

/// Writes the kept parts of `media` to `output`. With `full` every frame is
/// encoded again, otherwise only those that cannot be copied.
///
/// The file is built next to its destination and moved there when complete, so
/// an error leaves neither half a video nor a damaged copy of a previous one.
pub fn render(
    media: &Media,
    keeps: &[Span],
    output: &Path,
    encoder: Encoder,
    full: bool,
    ui: &Ui,
) -> Result<()> {
    let temp = temp::dir_in(folder(output))?;
    let result = temp.path().join("result").with_extension(extension(output));
    match &media.video {
        None => media.splice_audio(keeps, &result)?,
        Some(video) => {
            let encoder = encoder.resolve(video);
            let job = Job { media, video, keeps, encoder, temp: temp.path(), ui };
            let copied = !full
                && job
                    .smart(&result)
                    .inspect_err(|e| ui.say(&format!("Encoding the whole video again: {e:#}")))
                    .is_ok();
            if !copied {
                job.full(&result)?;
            }
        }
    }
    fs::rename(&result, output).with_context(|| format!("cannot write {}", output.display()))
}

/// The directory a file is in.
pub fn folder(file: &Path) -> &Path {
    file.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."))
}

/// A video to shorten. See `smart.rs` for the way that copies frames.
pub struct Job<'a> {
    pub media: &'a Media,
    pub video: &'a Video,
    pub keeps: &'a [Span],
    pub encoder: Encoder,
    /// Directory for intermediate files.
    pub temp: &'a Path,
    pub ui: &'a Ui,
}

impl Job<'_> {
    /// Encodes every kept frame again. Works with anything ffmpeg can read.
    fn full(&self, output: &Path) -> Result<()> {
        let audio = self.temp.join("full-audio.mov");
        self.media.splice_audio(self.keeps, &audio)?;

        let fps = self.video.fps;
        let count = (self.media.duration * fps).ceil() as usize;
        let times: Vec<f64> = (0..=count).map(|i| i as f64 / fps).collect();
        let ranges = frames(self.keeps, &times);
        ensure!(!ranges.is_empty(), "nothing left to show");
        let total = ranges.iter().map(|r| r.len() as u64).sum();

        // In a file, because it can be longer than Windows allows a command to be.
        let filter = self.temp.join("filter");
        let select = select(&ranges);
        fs::write(
            &filter,
            format!("fps={fps}:start_time=0,select='{select}',setpts=N/({fps}*TB)"),
        )?;
        let mut command = ffmpeg();
        command.args(DECODE).arg("-i").arg(&self.media.path).arg("-i").arg(&audio);
        command.args(["-map", "0:v:0", "-map", "1:a", "-c:a", "copy"]);
        command.arg("-/filter:v").arg(&filter);
        command.args(self.encoder.options(self.video)).args(["-movflags", "+faststart"]);
        encode(command.arg(output), |done| self.ui.progress("encoding", done, total))
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media::run;

    /// A picture with the number of the frame in binary, as eight bars.
    const NUMBERED: &str = "nullsrc=size=320x240:rate=30:duration=4,format=yuv420p,\
        geq=lum='if(bitand(N,pow(2,floor(X/40))),235,16)':cb=128:cr=128";

    /// The numbers of the frames of a video, read from the picture.
    fn numbers(video: &Path) -> Vec<usize> {
        let mut command = ffmpeg();
        command.arg("-i").arg(video).args(["-map", "0:v:0", "-fps_mode", "passthrough"]);
        command.args(["-vf", "scale=8:1:flags=area,format=gray", "-f", "rawvideo", "pipe:1"]);
        let bars = run(&mut command).unwrap();
        let number = |bars: &[u8; 8]| (0..8).filter(|i| bars[*i] > 128).map(|i| 1 << i).sum();
        bars.as_chunks().0.iter().map(number).collect()
    }

    /// When each frame of a video is shown, in order, then the end of the last.
    fn times(video: &Path) -> Vec<f64> {
        let mut command = std::process::Command::new("ffprobe");
        command.args(["-v", "error", "-select_streams", "v:0", "-of", "csv=p=0"]);
        command.args(["-show_entries", "packet=pts_time"]).arg(video);
        let text = String::from_utf8(run(&mut command).unwrap()).unwrap();
        let mut times: Vec<f64> =
            text.lines().map(|line| line.trim_matches(',').parse().unwrap()).collect();
        times.sort_by(f64::total_cmp);
        times.push(times.last().unwrap() + 1.0 / 30.0);
        times
    }

    /// Cuts a clip and checks that the frames shown are the right ones and that
    /// the sound lasts as long.
    fn check(name: &str, encoding: &str, full: bool) {
        let temp = tempfile::tempdir().unwrap();
        let (source, output) = (temp.path().join(name), temp.path().join("cut.mp4"));
        let mut command = ffmpeg();
        command.args(["-f", "lavfi", "-i", NUMBERED, "-f", "lavfi", "-i", "sine=duration=4"]);
        run(command.args(encoding.split(' ')).arg(&source)).unwrap();

        let media = Media::probe(&source).unwrap();
        let video = media.video.as_ref().unwrap();
        // Among others: from the second frame, one and two frames before a keyframe.
        let keeps = [(0.04, 0.31), (0.8, 1.2), (1.6, 2.52), (2.9, 3.7)];
        let keeps = keeps.map(|(start, end)| Span::new(start, end));
        let (encoder, ui) = (Encoder::Software, Ui::new(true));
        let job = Job { media: &media, video, keeps: &keeps, encoder, temp: temp.path(), ui: &ui };
        if full { job.full(&output) } else { job.smart(&output) }.unwrap();

        let before = numbers(&source);
        let ranges = frames(&keeps, &times(&source));
        let expected: Vec<usize> = ranges.into_iter().flatten().map(|i| before[i]).collect();
        assert_eq!(numbers(&output), expected);

        let sound = Media::probe(&output).unwrap().pcm().unwrap().len() as f64 / 16_000.0;
        let picture = times(&output).last().unwrap() - times(&output)[0];
        let kept: f64 = keeps.iter().map(Span::len).sum();
        assert!((sound - kept).abs() < 0.03, "{sound} s of sound instead of {kept}");
        assert!((picture - kept).abs() < 0.03, "{picture} s of picture instead of {kept}");
    }

    const H264: &str = "-c:v libx264 -pix_fmt yuv420p -g 25 -bf 2";

    #[test]
    fn copies_h264() {
        check("clip.mp4", H264, false);
    }

    #[test]
    fn copies_ten_bit_hevc() {
        let hevc =
            "-c:v libx265 -pix_fmt yuv420p10le -tag:v hvc1 -x265-params log-level=0:keyint=25";
        check("clip.mov", hevc, false);
    }

    #[test]
    fn copies_from_other_containers() {
        check("clip.mkv", H264, false);
    }

    #[test]
    fn keeps_a_variable_frame_rate() {
        let uneven = "-vf select=not(eq(mod(n\\,7)\\,3)) -fps_mode vfr";
        check("clip.mp4", &format!("{uneven} {H264}"), false);
    }

    #[test]
    fn encodes_everything() {
        check("clip.mp4", H264, true);
    }

    #[test]
    fn accepts_high_sample_rates() {
        check("clip.mov", &format!("{H264} -c:a pcm_s24le -ar 96000"), false);
    }

    #[test]
    fn a_failure_leaves_the_old_output_alone() {
        let temp = tempfile::tempdir().unwrap();
        let output = temp.path().join("cut.wav");
        fs::write(&output, "precious").unwrap();
        let media = Media {
            path: temp.path().join("missing.wav"),
            duration: 1.0,
            video: None,
            audio: crate::media::AudioFormat { rate: 48_000, channels: 1 },
        };
        let keeps = [Span::new(0.0, 1.0)];
        render(&media, &keeps, &output, Encoder::Auto, false, &Ui::new(true)).unwrap_err();
        assert_eq!(fs::read(&output).unwrap(), b"precious");
        assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 1, "temporary files left behind");
    }

    #[test]
    fn selection_covers_exactly_the_ranges() {
        assert_eq!(select(&[0..5, 9..10]), "if(lt(n,9),between(n,0,4),between(n,9,9))");
    }
}
