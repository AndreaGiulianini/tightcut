//! tightcut: removes silences and filler words from a video, locally.

mod cache;
mod fbank;
mod fillers;
mod media;
mod mp4;
mod plan;
mod render;
mod vad;
mod words;

use anyhow::{Result, ensure};
use clap::Parser;
use indicatif::{ProgressBar, ProgressStyle};
use media::Media;
use plan::{Cut, Reason, Span};
use render::Encoder;
use serde::{Serialize, de::DeserializeOwned};
use std::path::{Path, PathBuf};

/// Remove silences and filler words from a video, locally.
#[derive(Parser)]
#[command(version)]
struct Args {
    /// Video or audio file, anything ffmpeg can read
    input: PathBuf,
    /// Output file [default: <input>.cut.<ext>]
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Shorten the pauses longer than this, in seconds
    #[arg(long, default_value_t = 0.5)]
    max_silence: f64,
    /// Silence left on each side of a cut, in seconds
    #[arg(long, default_value_t = 0.08)]
    pad: f64,
    /// Only cut silences, keep the "ehm"s
    #[arg(long, conflicts_with = "aggressive")]
    no_fillers: bool,
    /// Also cut discourse markers next to a pause, such as "cioè" and "diciamo"
    #[arg(long)]
    aggressive: bool,
    /// Discourse markers for --aggressive, separated by commas
    #[arg(long, value_name = "WORDS", default_value = words::DEFAULT, hide_default_value = true)]
    markers: String,
    /// Video encoder
    #[arg(long, value_enum, default_value_t = Encoder::Auto)]
    encoder: Encoder,
    /// Encode the whole video again instead of copying what is not touched
    #[arg(long)]
    full: bool,
    /// Analyse the file again even if it was done before
    #[arg(long)]
    no_cache: bool,
    /// Show the cuts without making them
    #[arg(long)]
    dry_run: bool,
    /// Print the cuts as JSON on standard output
    #[arg(long)]
    json: bool,
    /// Only print errors
    #[arg(short, long)]
    quiet: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(args.max_silence >= 0.0 && args.pad >= 0.0, "times cannot be negative");
    let ui = Ui::new(args.quiet);

    let media = Media::probe(&args.input)?;
    let output = match &args.output {
        Some(path) => path.clone(),
        None => default_output(&args.input, media.video.is_some()),
    };
    let same = output.canonicalize().is_ok_and(|o| args.input.canonicalize().is_ok_and(|i| i == o));
    ensure!(!same, "the output would overwrite the input");

    let cuts = find_cuts(&args, &media, &ui)?;
    let keeps = plan::keeps(&cuts, media.duration);
    ui.clear();
    if args.json {
        println!(
            "{}",
            serde_json::to_string(&Report {
                duration: media.duration,
                cuts: &cuts,
                keeps: &keeps
            })?
        );
    }
    summary(&args, &cuts, media.duration);
    if args.dry_run {
        return Ok(());
    }
    // In a silent file only the padding at the two ends is left.
    ensure!(keeps.iter().any(|k| k.len() > 2.0 * args.pad), "no speech was found");

    let encoder = args.encoder.resolve();
    match &media.video {
        None => media.splice_audio(&keeps, &output)?,
        Some(video) => {
            let progress = |stage: &str, done, total| ui.progress(stage, done, total);
            let copied = !args.full
                && render::smart(&media, video, &keeps, &output, encoder, progress)
                    .inspect_err(|e| ui.say(&format!("Encoding the whole video again: {e:#}")))
                    .is_ok();
            if !copied {
                render::full(&media, video, &keeps, &output, encoder, progress)?;
            }
        }
    }
    ui.clear();
    ui.say(&format!("Wrote {}", output.display()));
    Ok(())
}

#[derive(Serialize)]
struct Report<'a> {
    duration: f64,
    cuts: &'a [Cut],
    keeps: &'a [Span],
}

fn find_cuts(args: &Args, media: &Media, ui: &Ui) -> Result<Vec<Cut>> {
    let progress = |stage: &str, done: u64, total: u64| ui.progress(stage, done, total);
    // Decoded once, and only if some analysis is missing from the cache.
    let pcm = std::cell::OnceCell::new();
    let pcm = || -> Result<&Vec<f32>> {
        if pcm.get().is_none() {
            progress("reading audio", 0, 0);
            let _ = pcm.set(media.pcm()?);
        }
        Ok(pcm.get().expect("just set"))
    };

    let pauses: Vec<Span> = cached(args, "pauses", || {
        let pcm = pcm()?;
        progress("finding pauses", 0, 0);
        vad::pauses(pcm)
    })?;
    let mut fillers: Vec<Span> = vec![];
    if !args.no_fillers {
        fillers = cached(args, "fillers", || {
            let model = cache::filler_model(&progress)?;
            let pcm = pcm()?;
            progress("loading model", 0, 0);
            let model = fillers::FillerModel::load(&model)?;
            let total = media.duration as u64;
            let probs =
                model.probabilities(pcm, |s| progress("finding fillers", s as u64, total))?;
            Ok(fillers::spans(&probs))
        })?;
    }
    let mut markers = vec![];
    if args.aggressive {
        let words: Vec<words::Word> = cached(args, "words", || {
            let model = cache::speech_model(&progress)?;
            let pcm = pcm()?;
            progress("transcribing", 0, 0);
            words::transcribe(&model, pcm)
        })?;
        markers = words::markers(&words, &args.markers, &pauses);
    }
    let settings = plan::Settings { max_silence: args.max_silence, pad: args.pad };
    Ok(plan::cuts(&pauses, &fillers, &markers, &settings))
}

/// Returns the remembered result, or computes and remembers it. Changing the
/// thresholds is then instantaneous, since they only affect the plan.
fn cached<T: Serialize + DeserializeOwned>(
    args: &Args,
    what: &str,
    compute: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let path = cache::analysis_path(&args.input, what)?;
    if !args.no_cache
        && let Some(value) = cache::load(&path)
    {
        return Ok(value);
    }
    let value = compute()?;
    cache::store(&path, &value)?;
    Ok(value)
}

fn default_output(input: &Path, video: bool) -> PathBuf {
    let extension = media::extension(input);
    let extension = match (video, extension.as_str()) {
        (true, "mp4" | "m4v" | "mov") => extension,
        (true, _) => "mp4".into(),
        (false, "mp3" | "wav" | "flac") => extension,
        (false, _) => "m4a".into(),
    };
    input.with_extension(format!("cut.{extension}"))
}

fn summary(args: &Args, cuts: &[Cut], duration: f64) {
    if args.dry_run && !args.json {
        for cut in cuts {
            let reason = format!("{:?}", cut.reason).to_lowercase();
            println!(
                "{} -> {}  {:5.2}s  {reason}",
                clock(cut.span.start),
                clock(cut.span.end),
                cut.span.len()
            );
        }
    }
    if args.quiet {
        return;
    }
    let count = |reason| cuts.iter().filter(|c| c.reason == reason).count();
    let removed: f64 = cuts.iter().map(|c| c.span.len()).sum();
    let mut parts = vec![format!("{} pauses", count(Reason::Silence))];
    if !args.no_fillers {
        parts.push(format!("{} fillers", count(Reason::Filler)));
    }
    if args.aggressive {
        parts.push(format!("{} markers", count(Reason::Marker)));
    }
    eprintln!(
        "{}: {} -> {}, {removed:.0}s shorter",
        parts.join(", "),
        clock(duration),
        clock(duration - removed)
    );
}

fn clock(t: f64) -> String {
    let minutes = (t / 60.0).floor();
    format!("{:02}:{:02}:{:05.2}", (minutes / 60.0).floor(), minutes % 60.0, t - minutes * 60.0)
}

/// Progress on standard error; nothing at all when quiet.
struct Ui {
    bar: ProgressBar,
    quiet: bool,
}

impl Ui {
    fn new(quiet: bool) -> Self {
        let bar = if quiet { ProgressBar::hidden() } else { ProgressBar::new_spinner() };
        bar.enable_steady_tick(std::time::Duration::from_millis(120));
        Self { bar, quiet }
    }

    /// Shows how far a stage is, or just its name when `total` is zero.
    fn progress(&self, stage: &str, done: u64, total: u64) {
        let template =
            if total > 0 { "{spinner} {msg} {wide_bar} {percent:>3}%" } else { "{spinner} {msg}" };
        if self.bar.message() != stage {
            self.bar.set_style(ProgressStyle::with_template(template).expect("valid template"));
            self.bar.set_message(stage.to_owned());
        }
        self.bar.set_length(total.max(1));
        self.bar.set_position(done);
    }

    fn say(&self, text: &str) {
        if !self.quiet {
            self.bar.suspend(|| eprintln!("{text}"));
        }
    }

    fn clear(&self) {
        self.bar.finish_and_clear();
    }
}
