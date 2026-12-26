//! Models and past analyses, kept in the user's cache directory.

use anyhow::{Context, Result, ensure};
use candle_core::{DType, Device};
use serde::{Serialize, de::DeserializeOwned};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

struct Remote {
    file: &'static str,
    url: &'static str,
    sha256: &'static str,
    megabytes: u32,
}

const FILLERS: Remote = Remote {
    file: "filled-pause-f16.safetensors",
    url: "https://huggingface.co/classla/wav2vecbert2-filledPause/resolve/de8def4ea3c32254a78a6bfdcb34a81ae13e5663/model.safetensors",
    sha256: "ce45cba63a78291b87bc881efb999a5b6fa690c582a849bd0b146c77c0e07a00",
    megabytes: 2322,
};

const SPEECH: Remote = Remote {
    file: "parakeet-ultra-q8.gguf",
    url: "https://huggingface.co/handy-computer/parakeet-ultra-gguf/resolve/a1539be1b849ea7463b88343e5277b373d0c4ea9/parakeet-ultra-Q8_0.gguf",
    sha256: "007a59761e9258779f189df396b50d12b83bb5b79e66df4b955c230d2f2a0a59",
    megabytes: 740,
};

fn root() -> Result<PathBuf> {
    let var = |name| std::env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from);
    let base = var("XDG_CACHE_HOME")
        .or_else(|| var("LOCALAPPDATA"))
        .or_else(|| Some(var("HOME")?.join(".cache")))
        .context("no home directory")?;
    Ok(base.join("tightcut"))
}

type Progress<'a> = &'a dyn Fn(&str, u64, u64);

/// The filled-pause model, downloaded on first use.
pub fn filler_model(progress: Progress) -> Result<PathBuf> {
    // Published in 32 bits; the GPU runs it in 16, which is half the disk space
    // and loads faster.
    get(&FILLERS, progress, |raw, out| {
        let mut tensors = candle_core::safetensors::load(raw, &Device::Cpu)?;
        for tensor in tensors.values_mut() {
            *tensor = tensor.to_dtype(DType::F16)?;
        }
        Ok(candle_core::safetensors::save(&tensors, out)?)
    })
}

/// The speech recogniser, downloaded on first use.
pub fn speech_model(progress: Progress) -> Result<PathBuf> {
    get(&SPEECH, progress, |raw, out| Ok(fs::rename(raw, out)?))
}

fn get(
    remote: &Remote,
    progress: Progress,
    install: impl Fn(&Path, &Path) -> Result<()>,
) -> Result<PathBuf> {
    let dir = root()?.join("models");
    let path = dir.join(remote.file);
    if path.exists() {
        return Ok(path);
    }
    fs::create_dir_all(&dir)?;
    let mut raw = tempfile::NamedTempFile::new_in(&dir)?;
    download(remote, raw.as_file_mut(), progress)
        .with_context(|| format!("cannot download {}", remote.url))?;
    // Moved in place only when complete, so an interruption leaves no half model.
    let ready = tempfile::NamedTempFile::new_in(&dir)?.into_temp_path();
    install(raw.path(), &ready)?;
    ready.persist(&path)?;
    Ok(path)
}

fn download(remote: &Remote, file: &mut File, progress: Progress) -> Result<()> {
    let label = format!("downloading {}", remote.file);
    let mut body = ureq::get(remote.url).call()?.into_body().into_reader();
    let mut hash = Sha256::new();
    let mut buffer = vec![0; 1 << 20];
    let mut done = 0;
    loop {
        let n = body.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        file.write_all(&buffer[..n])?;
        hash.update(&buffer[..n]);
        done += n as u64;
        progress(&label, done, remote.megabytes as u64 * 1_000_000);
    }
    file.flush()?;
    ensure!(format!("{:x}", hash.finalize()) == remote.sha256, "the file is corrupted");
    Ok(())
}

/// Where the analysis of a media file is remembered. The name depends on the
/// file's path, size and date, so an edited file is analysed again.
pub fn analysis_path(media: &Path, what: &str) -> Result<PathBuf> {
    let meta = fs::metadata(media)?;
    let modified = meta.modified()?.duration_since(std::time::UNIX_EPOCH)?.as_nanos();
    let version = env!("CARGO_PKG_VERSION");
    let key = format!("{version}|{}|{}|{modified}", media.canonicalize()?.display(), meta.len());
    let name = format!("{:x}", Sha256::digest(key));
    Ok(root()?.join("analysis").join(format!("{}-{what}.json", &name[..20])))
}

pub fn load<T: DeserializeOwned>(path: &Path) -> Option<T> {
    serde_json::from_slice(&fs::read(path).ok()?).ok()
}

pub fn store(path: &Path, value: &impl Serialize) -> Result<()> {
    fs::create_dir_all(path.parent().context("no parent")?)?;
    Ok(fs::write(path, serde_json::to_vec(value)?)?)
}
