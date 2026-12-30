//! Reads the index of a file: where each sample is, and when it is shown.

use super::{Name, Sample, Track, boxed, boxes};
use anyhow::{Context, Result, ensure};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

impl Track {
    /// Reads the first track of the given kind (`vide`, `soun`). There is none if
    /// the file has another format, or no index (a fragmented MP4).
    pub fn read(path: &Path, kind: &Name) -> Result<Option<Self>> {
        let Some(moov) = read_moov(path)? else { return Ok(None) };
        let mvhd = child(&moov, b"mvhd")?;
        let movie_scale = be32(mvhd, if version(mvhd) == 1 { 20 } else { 12 })?;
        for (_, trak) in boxes(&moov).filter(|(name, _)| name == b"trak") {
            let hdlr = child(child(trak, b"mdia")?, b"hdlr")?;
            if hdlr.get(8..12) == Some(kind) {
                let track = Self::parse(trak, *kind, movie_scale)?;
                return Ok(Some(track).filter(|t| !t.samples.is_empty()));
            }
        }
        Ok(None)
    }

    fn parse(trak: &[u8], kind: Name, movie_scale: u32) -> Result<Self> {
        let tkhd = child(trak, b"tkhd")?;
        let mdia = child(trak, b"mdia")?;
        let mdhd = child(mdia, b"mdhd")?;
        let (scale_at, language_at) = if version(mdhd) == 1 { (20, 32) } else { (12, 20) };
        let timescale = be32(mdhd, scale_at)?;
        let stbl = child(child(mdia, b"minf")?, b"stbl")?;

        let entries = sample_entries(child(stbl, b"stsd")?)?;
        let mut samples = locate_samples(stbl, entries.len())?;
        set_times(stbl, &mut samples)?;
        mark_keyframes(stbl, &mut samples)?;
        let last = samples.iter().map(Sample::end).max().unwrap_or(0);
        let (start, end) = played_part(trak, timescale, movie_scale, last)?;
        Ok(Self {
            kind,
            timescale,
            language: bytes(mdhd, language_at)?,
            geometry: *tkhd.last_chunk().context("truncated tkhd box")?,
            entries,
            samples,
            start,
            end,
        })
    }
}

/// The index of the file, if it looks like an MP4/MOV.
fn read_moov(path: &Path) -> Result<Option<Vec<u8>>> {
    let mut file = File::open(path)?;
    let length = file.metadata()?.len();
    let mut at = 0;
    while length - at >= 16 {
        let mut header = [0; 16];
        file.seek(SeekFrom::Start(at))?;
        file.read_exact(&mut header)?;
        let (size, skip) = match be32(&header, 0)? {
            0 => (length - at, 8), // up to the end of the file
            1 => (u64::from_be_bytes(bytes(&header, 8)?), 16),
            size => (size as u64, 8),
        };
        if size < skip || size > length - at {
            break;
        }
        if &header[4..8] == b"moov" {
            let mut moov = vec![0; (size - skip) as usize];
            file.seek(SeekFrom::Start(at + skip))?;
            file.read_exact(&mut moov)?;
            return Ok(Some(moov));
        }
        at += size;
    }
    Ok(None)
}

fn sample_entries(stsd: &[u8]) -> Result<Vec<Vec<u8>>> {
    let count = be32(stsd, 4)? as usize;
    let children = boxes(stsd.get(8..).context("truncated stsd box")?);
    let entries: Vec<_> = children.take(count).map(|(name, body)| boxed(&name, body)).collect();
    ensure!(entries.len() == count, "truncated stsd box");
    Ok(entries)
}

/// The samples with their place in the file, still without times. They are
/// stored in chunks, and only the chunks have an explicit offset.
fn locate_samples(stbl: &[u8], entries: usize) -> Result<Vec<Sample>> {
    let stsz = child(stbl, b"stsz")?;
    let (fixed, count) = (be32(stsz, 4)?, be32(stsz, 8)? as usize);
    let size = |i: usize| if fixed > 0 { Ok(fixed) } else { be32(stsz, 12 + i * 4) };
    let chunks: Vec<u64> = match find(stbl, b"co64") {
        Some(co64) => table(co64)?.into_iter().map(|[high, low]| join(high, low)).collect(),
        None => table(child(stbl, b"stco")?)?.into_iter().map(|[at]| at as u64).collect(),
    };

    // Each run describes the chunks from its first to that of the next run.
    let runs: Vec<[u32; 3]> = table(child(stbl, b"stsc")?)?;
    let ends = runs.iter().skip(1).map(|[first, ..]| *first).chain([chunks.len() as u32 + 1]);
    let mut samples = vec![];
    for (&[first, per_chunk, entry], end) in runs.iter().zip(ends) {
        ensure!(first >= 1 && (1..=entries).contains(&(entry as usize)), "bad stsc box");
        for chunk in first..end {
            let mut offset = *chunks.get(chunk as usize - 1).context("bad stsc box")?;
            for i in samples.len()..count.min(samples.len() + per_chunk as usize) {
                let size = size(i)?;
                samples.push(Sample { offset, size, entry: entry - 1, ..Default::default() });
                offset += size as u64;
            }
        }
    }
    ensure!(samples.len() == count, "bad stsc box");
    Ok(samples)
}

fn set_times(stbl: &[u8], samples: &mut [Sample]) -> Result<()> {
    let mut rest = samples.iter_mut();
    let mut time = 0;
    for [count, duration] in table(child(stbl, b"stts")?)? {
        for sample in rest.by_ref().take(count as usize) {
            (sample.dts, sample.pts, sample.duration) = (time, time, duration);
            time += duration as i64;
        }
    }
    if let Some(ctts) = find(stbl, b"ctts") {
        let mut rest = samples.iter_mut();
        for [count, delay] in table(ctts)? {
            for sample in rest.by_ref().take(count as usize) {
                sample.pts += delay as i32 as i64;
            }
        }
    }
    Ok(())
}

fn mark_keyframes(stbl: &[u8], samples: &mut [Sample]) -> Result<()> {
    let Some(stss) = find(stbl, b"stss") else {
        samples.iter_mut().for_each(|s| s.sync = true);
        return Ok(());
    };
    // `stps` is QuickTime's list of open-GOP keyframes.
    for list in [Some(stss), find(stbl, b"stps")].into_iter().flatten() {
        for [number] in table(list)? {
            let index = (number as usize).wrapping_sub(1);
            samples.get_mut(index).context("bad stss box")?.sync = true;
        }
    }
    Ok(())
}

/// The media times where the movie starts and stops playing the track, whose
/// samples finish at `last`.
fn played_part(trak: &[u8], timescale: u32, movie_scale: u32, last: i64) -> Result<(i64, i64)> {
    let Some(elst) = find(trak, b"edts").and_then(|edts| find(edts, b"elst")) else {
        return Ok((0, last));
    };
    // Duration in the movie and media time of each edit.
    let mut edits: Vec<(u64, i64)> = if version(elst) == 1 {
        let rows = table(elst)?.into_iter();
        rows.map(|[dh, dl, mh, ml, _]| (join(dh, dl), join(mh, ml) as i64)).collect()
    } else {
        let rows = table(elst)?.into_iter();
        rows.map(|[duration, media, _]| (duration as u64, media as i32 as i64)).collect()
    };
    // A leading gap (media time -1) delays the track.
    let gap: u64 = edits.iter().take_while(|e| e.1 < 0).map(|e| e.0).sum();
    edits.retain(|e| e.1 >= 0);
    ensure!(edits.len() == 1, "the source is already an edit of several parts");
    let (duration, media) = edits[0];

    // Rounded up: the movie clock is usually much coarser.
    let ticks = |d: u64| (d * timescale as u64).div_ceil(movie_scale.max(1) as u64) as i64;
    let end = if duration > 0 { last.min(media + ticks(duration)) } else { last };
    Ok((media - ticks(gap), end))
}

fn find<'a>(data: &'a [u8], name: &Name) -> Option<&'a [u8]> {
    boxes(data).find(|(n, _)| n == name).map(|(_, body)| body)
}

fn child<'a>(data: &'a [u8], name: &Name) -> Result<&'a [u8]> {
    find(data, name).with_context(|| format!("missing {} box", String::from_utf8_lossy(name)))
}

/// The version of a box that has one: 1 usually means 64-bit times.
fn version(data: &[u8]) -> u8 {
    data.first().copied().unwrap_or(0)
}

fn bytes<const N: usize>(data: &[u8], at: usize) -> Result<[u8; N]> {
    data.get(at..).and_then(|d| d.first_chunk()).copied().context("truncated box")
}

fn be32(data: &[u8], at: usize) -> Result<u32> {
    Ok(u32::from_be_bytes(bytes(data, at)?))
}

fn join(high: u32, low: u32) -> u64 {
    (high as u64) << 32 | low as u64
}

/// The rows of a table box: version and flags, a count, then N numbers each.
fn table<const N: usize>(data: &[u8]) -> Result<Vec<[u32; N]>> {
    let count = be32(data, 4)? as usize;
    let rows = data.get(8..8 + count * N * 4).context("truncated table")?;
    let numbers: Vec<u32> = rows.as_chunks().0.iter().map(|b| u32::from_be_bytes(*b)).collect();
    Ok(numbers.as_chunks().0.to_vec())
}
