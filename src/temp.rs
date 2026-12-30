//! Temporary directories that are deleted even when the program is interrupted,
//! because they can hold gigabytes.

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use tempfile::TempDir;

static CREATED: Mutex<Vec<PathBuf>> = Mutex::new(vec![]);

/// A new directory inside `parent`, deleted when dropped.
pub fn dir_in(parent: &Path) -> Result<TempDir> {
    let dir = tempfile::Builder::new()
        .prefix(".tightcut-")
        .tempdir_in(parent)
        .with_context(|| format!("cannot write in {}", parent.display()))?;
    CREATED.lock().expect("never poisoned").push(dir.path().to_owned());
    Ok(dir)
}

/// Makes Ctrl-C delete the directories created so far, then exit.
pub fn clean_on_interrupt() -> Result<()> {
    ctrlc::set_handler(|| {
        for dir in CREATED.lock().expect("never poisoned").iter() {
            // Fails for those already dropped, which is fine.
            let _ = std::fs::remove_dir_all(dir);
        }
        std::process::exit(130); // what shells report for Ctrl-C
    })?;
    Ok(())
}
