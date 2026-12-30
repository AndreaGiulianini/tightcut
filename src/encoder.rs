//! The video encoders of ffmpeg, and how to ask each for the same quality.

use crate::media::{Video, ffmpeg, run};
use clap::ValueEnum;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Encoder {
    /// The hardware encoder if it works, otherwise software.
    Auto,
    /// Apple hardware encoder.
    Videotoolbox,
    /// NVIDIA hardware encoder.
    Nvenc,
    /// x264 / x265.
    Software,
}

impl Encoder {
    /// Replaces `Auto` with an encoder that works for this video.
    pub fn resolve(self, video: &Video) -> Self {
        let hardware = if cfg!(target_os = "macos") { Self::Videotoolbox } else { Self::Nvenc };
        match self {
            Self::Auto if hardware.works(video) => hardware,
            Self::Auto => Self::Software,
            chosen => chosen,
        }
    }

    /// Tries to encode one frame. Having the graphics card is not enough: it may
    /// be too old for the format, or ffmpeg may be built without support for it.
    fn works(self, video: &Video) -> bool {
        let mut command = ffmpeg();
        command.args(["-f", "lavfi", "-i", "color=size=256x256", "-frames:v", "1"]);
        run(command.args(self.options(video)).args(["-f", "null", "-"])).is_ok()
    }

    /// ffmpeg options for a constant, visually transparent quality.
    pub fn options(self, video: &Video) -> Vec<&'static str> {
        let mut options = match (self, video.needs_hevc()) {
            (Self::Videotoolbox, false) => vec!["-c:v", "h264_videotoolbox", "-q:v", "65"],
            (Self::Videotoolbox, true) => vec!["-c:v", "hevc_videotoolbox", "-q:v", "65"],
            (Self::Nvenc, false) => vec!["-c:v", "h264_nvenc", "-cq", "20", "-preset", "p5"],
            (Self::Nvenc, true) => vec!["-c:v", "hevc_nvenc", "-cq", "22", "-preset", "p5"],
            (_, false) => vec!["-c:v", "libx264", "-crf", "18", "-preset", "veryfast"],
            (_, true) => vec!["-c:v", "libx265", "-crf", "20", "-preset", "veryfast"],
        };
        if !video.needs_hevc() {
            options.extend(["-pix_fmt", "yuv420p"]);
            return options;
        }
        options.extend(["-tag:v", "hvc1"]); // Apple's players want this name
        if video.ten_bit() {
            let format = if self == Self::Software { "yuv420p10le" } else { "p010le" };
            options.extend(["-profile:v", "main10", "-pix_fmt", format]);
        }
        options
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_finds_an_encoder_that_works() {
        for (codec, pixels) in [("h264", "yuv420p"), ("hevc", "yuv420p10le")] {
            let video = Video { codec: codec.into(), pixels: pixels.into(), fps: 30.0 };
            let chosen = Encoder::Auto.resolve(&video);
            assert_ne!(chosen, Encoder::Auto);
            assert!(chosen.works(&video), "{chosen:?} {codec}");
        }
    }
}
