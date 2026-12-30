//! The user's cache directory, and the analyses remembered in it.

use anyhow::{Context, Result};
use serde::{Serialize, de::DeserializeOwned};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

/// The subdirectory `name` of the cache, created if needed.
pub fn dir(name: &str) -> Result<PathBuf> {
    let var = |name| std::env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from);
    let base = var("XDG_CACHE_HOME")
        .or_else(|| var("LOCALAPPDATA"))
        .or_else(|| Some(var("HOME")?.join(".cache")))
        .context("no home directory")?;
    let dir = base.join("tightcut").join(name);
    fs::create_dir_all(&dir).with_context(|| format!("cannot create {}", dir.display()))?;
    Ok(dir)
}

/// Returns what was found in `media` the last time, or computes and remembers it.
/// With `fresh` it is always computed.
pub fn remember<T: Serialize + DeserializeOwned>(
    media: &Path,
    what: &str,
    fresh: bool,
    compute: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let path = dir("analysis")?.join(format!("{}-{what}.json", key(media)?));
    if !fresh && let Some(value) = load(&path) {
        return Ok(value);
    }
    let value = compute()?;
    fs::write(&path, serde_json::to_vec(&value)?)
        .with_context(|| format!("cannot write {}", path.display()))?;
    Ok(value)
}

/// Nothing if the file is missing or unreadable: it is computed again.
fn load<T: DeserializeOwned>(path: &Path) -> Option<T> {
    serde_json::from_slice(&fs::read(path).ok()?).ok()
}

/// Identifies the content of a file by its path, size and date, so that an
/// edited file is analysed again. So does a new version of the program.
fn key(media: &Path) -> Result<String> {
    let meta = fs::metadata(media)?;
    let modified = meta.modified()?.duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
    let version = env!("CARGO_PKG_VERSION");
    let text = format!("{version}|{}|{}|{modified}", media.canonicalize()?.display(), meta.len());
    Ok(format!("{:x}", Sha256::digest(text))[..20].to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edited_files_have_another_key() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let before = key(file.path()).unwrap();
        assert_eq!(key(file.path()).unwrap(), before);
        fs::write(file.path(), "longer").unwrap();
        assert_ne!(key(file.path()).unwrap(), before);
    }
}
