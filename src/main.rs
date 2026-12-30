//! tightcut: removes silences and filler words from a video, locally.

mod analysis;
mod cache;
mod encoder;
mod fbank;
mod fillers;
mod media;
mod models;
mod mp4;
mod plan;
mod render;
mod smart;
mod splice;
mod temp;
mod ui;
mod vad;
mod words;

use analysis::Analysis;
use anyhow::{Result, ensure};
use clap::Parser;
use encoder::Encoder;
use media::Media;
use plan::{Cut, Reason, Span};
use serde::Serialize;
use std::path::{Path, PathBuf};
use ui::Ui;

/// Remove silences and filler words from a video, locally.
#[derive(Parser)]
#[command(version)]
struct Args {
    /// Video or audio file, anything ffmpeg can read
    input: PathBuf,
    /// Output file, replaced if it exists [default: <input>.cut.<ext>]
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
    #[arg(long, value_name = "WORDS", requires = "aggressive")]
    #[arg(default_value = words::DEFAULT, hide_default_value = true)]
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
    temp::clean_on_interrupt()?;
    let ui = Ui::new(args.quiet);

    let media = Media::probe(&args.input)?;
    let default = || default_output(&args.input, media.video.is_some());
    let output = args.output.clone().unwrap_or_else(default);
    if !args.dry_run {
        check_output(&args.input, &output)?;
    }

    let cuts = find_cuts(&args, &media, &ui)?;
    let keeps = plan::keeps(&cuts, media.duration);
    ui.clear();
    if args.json {
        let report = Report { duration: media.duration, cuts: &cuts, keeps: &keeps };
        println!("{}", serde_json::to_string(&report)?);
    } else if args.dry_run {
        list(&cuts);
    }
    ui.say(&summary(&args, &cuts, media.duration));
    if args.dry_run {
        return Ok(());
    }

    // In a silent file only the padding at the two ends is left.
    ensure!(keeps.iter().any(|k| k.len() > 2.0 * args.pad), "no speech was found");
    render::render(&media, &keeps, &output, args.encoder, args.full, &ui)?;
    ui.clear();
    ui.say(&format!("Wrote {}", output.display()));
    Ok(())
}

fn default_output(input: &Path, video: bool) -> PathBuf {
    let extension = media::extension(input);
    let extension = match (video, extension.as_str()) {
        (true, "mp4" | "m4v" | "mov") => &extension,
        (true, _) => "mp4",
        (false, "mp3" | "wav" | "flac") => &extension,
        (false, _) => "m4a",
    };
    input.with_extension(format!("cut.{extension}"))
}

/// Finds out now, not after minutes of work, that the output cannot be written.
fn check_output(input: &Path, output: &Path) -> Result<()> {
    let folder = render::folder(output);
    ensure!(folder.is_dir(), "there is no folder {}", folder.display());
    ensure!(!output.is_dir(), "{} is a folder", output.display());
    ensure!(output.extension().is_some(), "the output needs an extension, such as .mp4");
    let same = output.canonicalize().is_ok_and(|o| input.canonicalize().is_ok_and(|i| i == o));
    ensure!(!same, "the output would replace the input");
    Ok(())
}

fn find_cuts(args: &Args, media: &Media, ui: &Ui) -> Result<Vec<Cut>> {
    let analysis = Analysis::new(media, args.no_cache, ui);
    let pauses = analysis.pauses()?;
    let fillers = if args.no_fillers { vec![] } else { analysis.fillers()? };
    let markers = if args.aggressive {
        words::markers(&analysis.words()?, &args.markers, &pauses)
    } else {
        vec![]
    };
    let settings = plan::Settings { max_silence: args.max_silence, pad: args.pad };
    Ok(plan::cuts(&pauses, &fillers, &markers, &settings))
}

/// What `--json` prints.
#[derive(Serialize)]
struct Report<'a> {
    duration: f64,
    cuts: &'a [Cut],
    keeps: &'a [Span],
}

fn list(cuts: &[Cut]) {
    for Cut { span, reason } in cuts {
        let (start, end) = (clock(span.start), clock(span.end));
        println!("{start} -> {end}  {:5.2}s  {}", span.len(), reason.name());
    }
}

fn summary(args: &Args, cuts: &[Cut], duration: f64) -> String {
    let count = |reason| cuts.iter().filter(|c| c.reason == reason).count();
    let mut parts = vec![format!("{} pauses", count(Reason::Silence))];
    if !args.no_fillers {
        parts.push(format!("{} fillers", count(Reason::Filler)));
    }
    if args.aggressive {
        parts.push(format!("{} markers", count(Reason::Marker)));
    }
    let removed: f64 = cuts.iter().map(|c| c.span.len()).sum();
    let (before, after) = (clock(duration), clock(duration - removed));
    format!("{}: {before} -> {after}, {removed:.0}s shorter", parts.join(", "))
}

fn clock(t: f64) -> String {
    let minutes = (t / 60.0).floor();
    format!("{:02}:{:02}:{:05.2}", (minutes / 60.0).floor(), minutes % 60.0, t - minutes * 60.0)
}
