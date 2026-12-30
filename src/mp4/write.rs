//! Writes a new file from samples that are scattered over others.

use super::{Name, Track, boxed};
use crate::media::extension;
use anyhow::Result;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};

/// A track to write: `files[i]` is where the data of `track.samples[i]` lives,
/// as an index into the sources given to [`write`].
pub struct Output {
    pub track: Track,
    pub files: Vec<usize>,
}

/// Consecutive samples of a track, stored together.
struct Chunk {
    track: usize,
    samples: Range<usize>,
    /// From the beginning of the data.
    offset: u64,
}

/// Writes a new file, index first so that it can be streamed. `progress` receives
/// the bytes written so far and those to write.
pub fn write(
    path: &Path,
    sources: &[PathBuf],
    tracks: &[Output],
    progress: impl Fn(u64, u64),
) -> Result<()> {
    let quicktime = extension(path) == "mov";
    let brand: &[u8] =
        if quicktime { b"qt  \0\0\x02\0qt  " } else { b"isom\0\0\x02\0isomiso2mp41" };
    let ftyp = boxed(b"ftyp", brand);
    let chunks = interleave(tracks);
    let total: u64 = tracks.iter().flat_map(|t| &t.track.samples).map(|s| s.size as u64).sum();
    // The size of the data is written in 64 bits, after the name.
    let mdat = [&1u32.to_be_bytes(), b"mdat", &(total + 16).to_be_bytes()[..]].concat();
    // Where the data begins does not change the size of the index, so a first
    // pass with a dummy value tells it.
    let data = ftyp.len() + moov(tracks, &chunks, 0).len() + mdat.len();

    let mut out = BufWriter::with_capacity(1 << 20, File::create(path)?);
    out.write_all(&ftyp)?;
    out.write_all(&moov(tracks, &chunks, data as u64))?;
    out.write_all(&mdat)?;
    let mut files = sources.iter().map(File::open).collect::<std::io::Result<Vec<_>>>()?;
    let mut done = 0;
    for chunk in &chunks {
        done += copy(&tracks[chunk.track], chunk.samples.clone(), &mut files, &mut out)?;
        progress(done, total);
    }
    Ok(out.flush()?)
}

/// Copies the data of some samples and returns its size.
fn copy(
    output: &Output,
    samples: Range<usize>,
    files: &mut [File],
    out: &mut impl Write,
) -> Result<u64> {
    let mut rest = samples.map(|i| (output.files[i], &output.track.samples[i])).peekable();
    let mut copied = 0;
    while let Some((file, first)) = rest.next() {
        // Neighbouring samples are read in one go.
        let mut end = first.offset + first.size as u64;
        while let Some((_, next)) = rest.next_if(|(f, s)| *f == file && s.offset == end) {
            end += next.size as u64;
        }
        let mut buffer = vec![0; (end - first.offset) as usize];
        files[file].seek(SeekFrom::Start(first.offset))?;
        files[file].read_exact(&mut buffer)?;
        out.write_all(&buffer)?;
        copied += buffer.len() as u64;
    }
    Ok(copied)
}

/// Groups samples in half-second chunks, alternating between tracks. A chunk has
/// a single sample description.
fn interleave(tracks: &[Output]) -> Vec<Chunk> {
    let mut chunks = vec![];
    let mut next = vec![0; tracks.len()]; // first sample not yet in a chunk
    let mut offset = 0;
    let time = |t: usize, i: usize| {
        let track = &tracks[t].track;
        track.samples.get(i).map(|s| s.dts as f64 / track.timescale as f64)
    };
    while let Some((t, start)) = (0..tracks.len())
        .filter_map(|t| Some((t, time(t, next[t])?)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
    {
        let samples = &tracks[t].track.samples;
        let first = next[t];
        let mut end = first + 1;
        while time(t, end).is_some_and(|now| now < start + 0.5)
            && samples[end].entry == samples[first].entry
        {
            end += 1;
        }
        chunks.push(Chunk { track: t, samples: first..end, offset });
        offset += samples[first..end].iter().map(|s| s.size as u64).sum::<u64>();
        next[t] = end;
    }
    chunks
}

/// Units per second of the times that concern the whole movie.
const MOVIE_SCALE: u32 = 90_000;

/// The index. `data` is where the data begins in the file.
fn moov(tracks: &[Output], chunks: &[Chunk], data: u64) -> Vec<u8> {
    let longest = tracks.iter().map(|t| duration(&t.track)).max().unwrap_or(0);
    let [high, low] = split(longest);
    let mut mvhd = vec![1 << 24, 0, 0, 0, 0, MOVIE_SCALE, high, low];
    mvhd.extend([0x10000, 0x1000000, 0, 0]); // normal speed, full volume
    mvhd.extend([0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000]); // no transformation
    mvhd.extend([0, 0, 0, 0, 0, 0, tracks.len() as u32 + 1]);

    let mut body = numbers(b"mvhd", &mvhd);
    for (t, output) in tracks.iter().enumerate() {
        let chunks: Vec<&Chunk> = chunks.iter().filter(|c| c.track == t).collect();
        body.extend(trak(&output.track, t as u32 + 1, &chunks, data));
    }
    boxed(b"moov", &body)
}

/// How long the movie plays a track.
fn duration(track: &Track) -> u64 {
    let ticks = (track.end - track.start) as u128;
    (ticks * MOVIE_SCALE as u128 / track.timescale as u128) as u64
}

fn trak(track: &Track, id: u32, chunks: &[&Chunk], data: u64) -> Vec<u8> {
    let [high, low] = split(duration(track));
    let [start_high, start_low] = split(track.start as u64);
    let volume = if is_sound(track) { [1, 0, 0, 0] } else { [0; 4] };

    let enabled = (1 << 24) | 3;
    let tkhd = be_bytes(&[enabled, 0, 0, 0, 0, id, 0, high, low, 0, 0, 0]);
    let tkhd = boxed(b"tkhd", &[&tkhd, &volume[..], &track.geometry].concat());
    let elst = numbers(b"elst", &[1 << 24, 1, high, low, start_high, start_low, 0x10000]);
    let mdia = [mdhd(track), hdlr(track), minf(track, chunks, data)].concat();
    boxed(b"trak", &[tkhd, boxed(b"edts", &elst), boxed(b"mdia", &mdia)].concat())
}

fn mdhd(track: &Track) -> Vec<u8> {
    let [high, low] = split(track.samples.iter().map(|s| s.duration as u64).sum());
    let fields = be_bytes(&[1 << 24, 0, 0, 0, 0, track.timescale, high, low]);
    boxed(b"mdhd", &[&fields, &track.language[..], &[0; 2]].concat())
}

fn hdlr(track: &Track) -> Vec<u8> {
    boxed(b"hdlr", &[&[0; 8], &track.kind[..], &[0; 13]].concat())
}

fn minf(track: &Track, chunks: &[&Chunk], data: u64) -> Vec<u8> {
    let header =
        if is_sound(track) { numbers(b"smhd", &[0, 0]) } else { numbers(b"vmhd", &[1, 0, 0]) };
    // One data reference: this same file.
    let dref = [be_bytes(&[0, 1]), numbers(b"url ", &[1])].concat();
    let dinf = boxed(b"dinf", &boxed(b"dref", &dref));
    boxed(b"minf", &[header, dinf, stbl(track, chunks, data)].concat())
}

/// The tables that describe every sample.
fn stbl(track: &Track, chunks: &[&Chunk], data: u64) -> Vec<u8> {
    let samples = &track.samples;
    let stsd = [be_bytes(&[0, track.entries.len() as u32]), track.entries.concat()].concat();
    let mut tables = vec![boxed(b"stsd", &stsd)];
    tables.push(runs(b"stts", samples.iter().map(|s| s.duration)));
    if samples.iter().any(|s| s.pts != s.dts) {
        tables.push(runs(b"ctts", samples.iter().map(|s| (s.pts - s.dts) as u32)));
    }
    if samples.iter().any(|s| !s.sync) {
        let keyframes = (1..).zip(samples).filter(|(_, s)| s.sync).map(|(number, _)| [number]);
        tables.push(table(b"stss", &keyframes.collect::<Vec<_>>()));
    }
    if is_sound(track) {
        tables.push(preroll(samples.len() as u32));
    }
    tables.push(stsc(track, chunks));
    let sizes = samples.iter().map(|s| s.size);
    tables.push(numbers(
        b"stsz",
        &[0, 0, samples.len() as u32].into_iter().chain(sizes).collect::<Vec<_>>(),
    ));
    let offsets: Vec<[u32; 2]> = chunks.iter().map(|c| split(data + c.offset)).collect();
    tables.push(table(b"co64", &offsets));
    boxed(b"stbl", &tables.concat())
}

/// How many samples each chunk has, and their description. Only the chunks that
/// differ from the one before are listed.
fn stsc(track: &Track, chunks: &[&Chunk]) -> Vec<u8> {
    let mut rows: Vec<[u32; 3]> = vec![];
    for (number, chunk) in (1..).zip(chunks) {
        let entry = track.samples[chunk.samples.start].entry + 1;
        let row = [number, chunk.samples.len() as u32, entry];
        if rows.last().is_none_or(|last| last[1..] != row[1..]) {
            rows.push(row);
        }
    }
    table(b"stsc", &rows)
}

/// Declares that every AAC frame needs the one before it. Without this group
/// Apple's players assume the encoder delay is not in the edit list, skip it
/// twice and play the sound 44 ms early.
fn preroll(samples: u32) -> Vec<u8> {
    let roll = u32::from_be_bytes(*b"roll");
    let distance = (-1i16).to_be_bytes();
    let sgpd = [be_bytes(&[1 << 24, roll, 2, 1]), distance.to_vec()].concat();
    [boxed(b"sgpd", &sgpd), numbers(b"sbgp", &[0, roll, 1, samples, 1])].concat()
}

fn is_sound(track: &Track) -> bool {
    &track.kind == b"soun"
}

fn split(x: u64) -> [u32; 2] {
    [(x >> 32) as u32, x as u32]
}

fn be_bytes(numbers: &[u32]) -> Vec<u8> {
    numbers.iter().flat_map(|n| n.to_be_bytes()).collect()
}

/// A box made of 32-bit numbers, version and flags included.
fn numbers(name: &Name, numbers: &[u32]) -> Vec<u8> {
    boxed(name, &be_bytes(numbers))
}

/// A box with version and flags, a count, then the rows.
fn table<const N: usize>(name: &Name, rows: &[[u32; N]]) -> Vec<u8> {
    numbers(name, &[&[0, rows.len() as u32], rows.as_flattened()].concat())
}

/// A run-length encoded table: each row is a count and a value.
fn runs(name: &Name, values: impl Iterator<Item = u32>) -> Vec<u8> {
    let mut rows: Vec<[u32; 2]> = vec![];
    for value in values {
        match rows.last_mut() {
            Some([count, last]) if *last == value => *count += 1,
            _ => rows.push([1, value]),
        }
    }
    table(name, &rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sound_declares_its_preroll() {
        let boxes = preroll(3);
        assert_eq!(boxes[..26], *b"\0\0\0\x1asgpd\x01\0\0\0roll\0\0\0\x02\0\0\0\x01\xff\xff");
        assert_eq!(boxes[26..], *b"\0\0\0\x1csbgp\0\0\0\0roll\0\0\0\x01\0\0\0\x03\0\0\0\x01");
    }

    #[test]
    fn equal_values_share_a_row() {
        let expected = numbers(b"stts", &[0, 2, 3, 100, 1, 150]);
        assert_eq!(runs(b"stts", [100, 100, 100, 150].into_iter()), expected);
    }
}
