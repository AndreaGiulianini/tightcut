//! Just enough of the MP4/MOV container to copy compressed frames around.
//!
//! ffmpeg cannot join its own fragments to untouched source video: the two have
//! different codec parameters and its concat keeps only one set. The container
//! has no such limit, each frame can point at its own sample description. So
//! this module reads the sample tables of the source and of the re-encoded
//! fragments, and writes a file whose frames come from all of them.
//!
//! The format is ISO/IEC 14496-12: a tree of boxes, each with a size and a name.

mod read;
mod write;

pub use write::{Output, write};

/// The name of a box, or of anything else that has a four-letter code.
type Name = [u8; 4];

#[derive(Clone, Debug)]
pub struct Track {
    /// `vide` or `soun`.
    pub kind: Name,
    /// Units per second of all the times below.
    pub timescale: u32,
    pub language: [u8; 2],
    /// Rotation matrix, width and height, as stored in the track header.
    pub geometry: [u8; 44],
    /// Sample descriptions: codec parameters, colour, and so on.
    pub entries: Vec<Vec<u8>>,
    /// In decoding order.
    pub samples: Vec<Sample>,
    /// Media time at the beginning of the movie, negative if the track starts
    /// later, and media time where playback stops.
    pub start: i64,
    pub end: i64,
}

/// A compressed video frame, or a packet of sound.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sample {
    /// Position in the file.
    pub offset: u64,
    pub size: u32,
    /// Decoding and presentation time.
    pub dts: i64,
    pub pts: i64,
    pub duration: u32,
    /// Can be decoded without the ones before.
    pub sync: bool,
    /// Index into [`Track::entries`].
    pub entry: u32,
}

impl Sample {
    /// Media time where the sample stops being shown.
    pub fn end(&self) -> i64 {
        self.pts + self.duration as i64
    }
}

/// Drops from a video sample description what would tell apart frames that must
/// look the same. The bit rate is just a comment. Dolby Vision metadata is
/// missing from the re-encoded frames, and a player switching it on and off at
/// every cut would make the picture flicker; without it, all are plain HDR.
pub fn plain_entry(entry: &[u8]) -> Vec<u8> {
    const FIELDS: usize = 86; // box header and the fixed video fields
    let Some(children) = entry.get(FIELDS..) else { return entry.to_vec() };
    let mut out = entry[..FIELDS].to_vec();
    for (name, body) in boxes(children) {
        if !matches!(&name, b"btrt" | b"dvcC" | b"dvvC" | b"dvwC") {
            out.extend(boxed(&name, body));
        }
    }
    let size = out.len() as u32;
    out[..4].copy_from_slice(&size.to_be_bytes());
    out
}

/// Iterates over the boxes in `data`, stopping at the first malformed one.
fn boxes(mut data: &[u8]) -> impl Iterator<Item = (Name, &[u8])> {
    std::iter::from_fn(move || {
        let mut size = u32::from_be_bytes(*data.first_chunk()?) as usize;
        let name = *data.get(4..)?.first_chunk()?;
        let mut header = 8;
        if size == 1 {
            size = u64::from_be_bytes(*data.get(8..)?.first_chunk()?) as usize;
            header = 16;
        } else if size == 0 {
            size = data.len();
        }
        let body = data.get(header..size)?;
        data = &data[size..];
        Some((name, body))
    })
}

fn boxed(name: &Name, body: &[u8]) -> Vec<u8> {
    [&(body.len() as u32 + 8).to_be_bytes(), name, body].concat()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn written_tracks_read_back() {
        let dir = tempfile::tempdir().unwrap();
        let (source, path) = (dir.path().join("source"), dir.path().join("out.mp4"));
        std::fs::write(&source, (0..=255).collect::<Vec<u8>>()).unwrap();
        // Two sample descriptions, B-frame style reordering, a variable frame rate.
        let sample = |offset, dts, pts, duration, sync, entry| Sample {
            offset,
            size: 10,
            dts,
            pts,
            duration,
            sync,
            entry,
        };
        let samples = vec![
            sample(100, 0, 200, 100, true, 0),
            sample(50, 100, 400, 100, false, 0),
            sample(60, 200, 300, 150, false, 0),
            sample(0, 350, 550, 100, true, 1),
        ];
        let track = Track {
            kind: *b"vide",
            timescale: 1000,
            language: [0x55, 0xc4],
            geometry: [7; 44],
            entries: vec![boxed(b"avc1", &[1; 90]), boxed(b"avc1", &[2; 94])],
            samples: samples.clone(),
            start: 200,
            end: 650,
        };
        let output = Output { track: track.clone(), files: vec![0; 4] };
        write(&path, &[source], &[output], |_, _| {}).unwrap();

        let back = Track::read(&path, b"vide").unwrap().unwrap();
        assert_eq!((back.entries, back.geometry), (track.entries, track.geometry));
        assert_eq!((back.start, back.end), (200, 650));
        let bytes = std::fs::read(&path).unwrap();
        for (a, b) in samples.iter().zip(&back.samples) {
            assert_eq!(Sample { offset: a.offset, ..b.clone() }, *a);
            assert_eq!(bytes[b.offset as usize] as u64, a.offset, "wrong data");
        }
    }

    #[test]
    fn other_formats_are_not_read() {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), b"not a video at all, sorry").unwrap();
        assert!(Track::read(file.path(), b"vide").unwrap().is_none());
    }

    #[test]
    fn dolby_vision_and_bit_rate_are_stripped() {
        let mut body = vec![0; 78];
        body.extend(boxed(b"hvcC", &[1, 2, 3]));
        body.extend(boxed(b"dvvC", &[9; 24]));
        body.extend(boxed(b"colr", &[4]));
        body.extend(boxed(b"btrt", &[0; 12]));
        let stripped = plain_entry(&boxed(b"hvc1", &body));
        let (name, body) = boxes(&stripped).next().unwrap();
        assert_eq!((&name, body.len() + 8), (b"hvc1", stripped.len()));
        let names: Vec<Name> = boxes(&body[78..]).map(|(name, _)| name).collect();
        assert_eq!(names, [*b"hvcC", *b"colr"]);
    }
}
