//! The models that are too large to ship with the program, downloaded on first use.

use crate::ui::Ui;
use crate::{cache, temp};
use anyhow::{Context, Result, ensure};
use candle_core::{DType, Device, safetensors};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

struct Remote {
    file: &'static str,
    url: &'static str,
    sha256: &'static str,
    megabytes: u64,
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

/// The filled-pause model.
pub fn fillers(ui: &Ui) -> Result<PathBuf> {
    get(&FILLERS, ui, halve)
}

/// The speech recogniser.
pub fn speech(ui: &Ui) -> Result<PathBuf> {
    get(&SPEECH, ui, |_| Ok(()))
}

/// Rewrites 32-bit weights in 16 bits: that is how the GPU runs them, they take
/// half the disk space and load faster.
fn halve(path: &Path) -> Result<()> {
    let mut tensors = safetensors::load(path, &Device::Cpu)?;
    for tensor in tensors.values_mut() {
        *tensor = tensor.to_dtype(DType::F16)?;
    }
    Ok(safetensors::save(&tensors, path)?)
}

/// Downloads a model, unless it is already there, and prepares it.
fn get(remote: &Remote, ui: &Ui, prepare: impl Fn(&Path) -> Result<()>) -> Result<PathBuf> {
    let dir = cache::dir("models")?;
    let path = dir.join(remote.file);
    if !path.exists() {
        // Moved in place only when complete, so there is never half a model.
        let temp = temp::dir_in(&dir)?;
        let partial = temp.path().join(remote.file);
        download(remote, &partial, ui)
            .with_context(|| format!("cannot download {}", remote.url))?;
        prepare(&partial)?;
        fs::rename(&partial, &path)?;
    }
    Ok(path)
}

fn download(remote: &Remote, path: &Path, ui: &Ui) -> Result<()> {
    let stage = format!("downloading {}", remote.file);
    let mut body = ureq::get(remote.url).call()?.into_body().into_reader();
    let mut file = File::create(path)?;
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
        ui.progress(&stage, done, remote.megabytes * 1_000_000);
    }
    ensure!(format!("{:x}", hash.finalize()) == remote.sha256, "the file is corrupted");
    Ok(())
}
