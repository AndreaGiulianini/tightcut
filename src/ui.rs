//! Progress and messages, on standard error.

use indicatif::{ProgressBar, ProgressStyle};
use std::time::Duration;

/// Shows nothing at all when quiet.
pub struct Ui {
    bar: ProgressBar,
    quiet: bool,
}

impl Ui {
    pub fn new(quiet: bool) -> Self {
        let bar = if quiet { ProgressBar::hidden() } else { ProgressBar::new_spinner() };
        bar.enable_steady_tick(Duration::from_millis(120));
        Self { bar, quiet }
    }

    /// Shows a stage whose length is unknown.
    pub fn stage(&self, name: &str) {
        self.show(name, "{spinner} {msg}");
    }

    /// Shows how far a stage is.
    pub fn progress(&self, name: &str, done: u64, total: u64) {
        self.show(name, "{spinner} {msg} {wide_bar} {percent:>3}%");
        self.bar.set_length(total);
        self.bar.set_position(done);
    }

    fn show(&self, name: &str, template: &str) {
        if self.bar.message() != name {
            self.bar.set_style(ProgressStyle::with_template(template).expect("valid template"));
            self.bar.set_message(name.to_owned());
        }
    }

    pub fn say(&self, text: &str) {
        if !self.quiet {
            self.bar.suspend(|| eprintln!("{text}"));
        }
    }

    /// Removes the progress from the screen, until the next stage.
    pub fn clear(&self) {
        self.bar.finish_and_clear();
    }
}
