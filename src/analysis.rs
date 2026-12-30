//! Runs the models on the audio of a file, once: the results are remembered.

use crate::media::Media;
use crate::plan::Span;
use crate::ui::Ui;
use crate::words::{self, Word};
use crate::{cache, fillers, models, vad};
use anyhow::Result;
use serde::{Serialize, de::DeserializeOwned};
use std::cell::OnceCell;

pub struct Analysis<'a> {
    media: &'a Media,
    /// Ignore what is remembered.
    fresh: bool,
    ui: &'a Ui,
    pcm: OnceCell<Vec<f32>>,
}

impl<'a> Analysis<'a> {
    pub fn new(media: &'a Media, fresh: bool, ui: &'a Ui) -> Self {
        Self { media, fresh, ui, pcm: OnceCell::new() }
    }

    /// Stretches where nobody is speaking.
    pub fn pauses(&self) -> Result<Vec<Span>> {
        self.remember("pauses", || {
            let pcm = self.pcm()?;
            self.ui.stage("finding pauses");
            vad::pauses(pcm)
        })
    }

    /// Hesitations: "ehm", "eee", "mmm".
    pub fn fillers(&self) -> Result<Vec<Span>> {
        self.remember("fillers", || {
            let weights = models::fillers(self.ui)?;
            let pcm = self.pcm()?;
            self.ui.stage("loading model");
            let model = fillers::FillerModel::load(&weights)?;
            let total = self.media.duration as u64;
            let progress = |done| self.ui.progress("finding fillers", done as u64, total);
            Ok(fillers::spans(&model.probabilities(pcm, progress)?))
        })
    }

    /// Everything that is said.
    pub fn words(&self) -> Result<Vec<Word>> {
        self.remember("words", || {
            let model = models::speech(self.ui)?;
            let pcm = self.pcm()?;
            self.ui.stage("transcribing");
            words::transcribe(&model, pcm)
        })
    }

    /// The audio, decoded the first time a model needs it.
    fn pcm(&self) -> Result<&[f32]> {
        if self.pcm.get().is_none() {
            self.ui.stage("reading audio");
            let _ = self.pcm.set(self.media.pcm()?);
        }
        Ok(self.pcm.get().expect("just set"))
    }

    fn remember<T: Serialize + DeserializeOwned>(
        &self,
        what: &str,
        compute: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        cache::remember(&self.media.path, what, self.fresh, compute)
    }
}
