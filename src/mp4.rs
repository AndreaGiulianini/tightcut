//! Just enough of the MP4/MOV container to copy compressed frames around.
//!
//! ffmpeg cannot join its own fragments to untouched source video: the two have
//! different codec parameters and its concat keeps only one set. The container
//! has no such limit, each frame can point at its own sample description. So
//! this module reads the sample tables of the source and of the re-encoded
//! fragments, and writes a file whose frames come from all of them.

use crate::media::extension;
use anyhow::{Context, Result, ensure};
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq)]
pub struct Sample {
    pub offset: u64,
    pub size: u32,
    /// Decoding and presentation time, in track units.
    pub dts: i64,
    pub pts: i64,
    pub duration: u32,
    pub sync: bool,
    /// Index into [`Track::entries`].
    pub entry: u32,
}

#[derive(Clone, Debug)]
pub struct Track {
    pub kind: [u8; 4],
    pub timescale: u32,
    pub language: [u8; 2],
    /// Rotation matrix, width and height, as stored in the track header.
    pub geometry: [u8; 44],
    /// Sample descriptions: codec parameters, colour, and so on.
    pub entries: Vec<Vec<u8>>,
    pub samples: Vec<Sample>,
    /// Media time at the beginning of the movie, negative if the track starts
    /// later, and media time where playback stops.
    pub start: i64,
    pub end: i64,
}

impl Track {
    /// Reads the first track of the given kind (`vide`, `soun`). There is none if
    /// the file has another format, or no index (a fragmented MP4).
    pub fn read(path: &Path, kind: &Name) -> Result<Option<Self>> {
        let Some(moov) = read_moov(path)? else { return Ok(None) };
        let mvhd = child(&moov, b"mvhd")?;
        let movie_scale = be32(mvhd, if mvhd.first() == Some(&1) { 20 } else { 12 })?;
        for (_, trak) in boxes(&moov).filter(|(name, _)| name == b"trak") {
            let hdlr = child(child(trak, b"mdia")?, b"hdlr")?;
            if hdlr.get(8..12) == Some(kind) {
                let track = parse_track(trak, *kind, movie_scale)?;
                return Ok(Some(track).filter(|t| !t.samples.is_empty()));
            }
        }
        Ok(None)
    }
}

type Name = [u8; 4];

/// Iterates over the boxes in `data`, stopping at the first malformed one.
fn boxes(mut data: &[u8]) -> impl Iterator<Item = (Name, &[u8])> {
    std::iter::from_fn(move || {
        let mut size = be32(data, 0).ok()? as usize;
        let name = data.get(4..8)?.try_into().ok()?;
        let mut header = 8;
        if size == 1 {
            size = be64(data, 8).ok()? as usize;
            header = 16;
        } else if size == 0 {
            size = data.len();
        }
        let body = data.get(header..size)?;
        data = &data[size..];
        Some((name, body))
    })
}

fn find<'a>(data: &'a [u8], name: &Name) -> Option<&'a [u8]> {
    boxes(data).find(|(n, _)| n == name).map(|(_, body)| body)
}

fn child<'a>(data: &'a [u8], name: &Name) -> Result<&'a [u8]> {
    find(data, name).with_context(|| format!("missing {} box", String::from_utf8_lossy(name)))
}

fn be32(data: &[u8], at: usize) -> Result<u32> {
    let bytes = data.get(at..at + 4).context("truncated box")?;
    Ok(u32::from_be_bytes(bytes.try_into()?))
}

fn be64(data: &[u8], at: usize) -> Result<u64> {
    let bytes = data.get(at..at + 8).context("truncated box")?;
    Ok(u64::from_be_bytes(bytes.try_into()?))
}

/// The rows of a full box: version and flags, a count, then the entries.
fn table(data: &[u8], columns: usize) -> Result<Vec<&[u8]>> {
    let count = be32(data, 4)? as usize;
    let rows = data.get(8..8 + count * columns * 4).context("truncated table")?;
    Ok(rows.chunks_exact(columns * 4).collect())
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
            0 => (length - at, 8),
            1 => (be64(&header, 8)?, 16),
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

fn parse_track(trak: &[u8], kind: Name, movie_scale: u32) -> Result<Track> {
    let tkhd = child(trak, b"tkhd")?;
    let geometry = tkhd.len().checked_sub(44).context("truncated tkhd")?;
    let mdia = child(trak, b"mdia")?;
    let mdhd = child(mdia, b"mdhd")?;
    let (scale_at, language_at) = if mdhd[0] == 1 { (20, 32) } else { (12, 20) };
    let timescale = be32(mdhd, scale_at)?;
    let stbl = child(child(mdia, b"minf")?, b"stbl")?;

    let stsd = child(stbl, b"stsd")?;
    let mut entries = vec![];
    let mut rest = stsd.get(8..).context("truncated stsd")?;
    while entries.len() < be32(stsd, 4)? as usize {
        let entry = rest.get(..be32(rest, 0)? as usize).context("truncated stsd")?;
        rest = &rest[entry.len()..];
        entries.push(entry.to_vec());
    }

    let samples = parse_samples(stbl, entries.len())?;
    let last = samples.iter().map(|s| s.pts + s.duration as i64).max().unwrap_or(0);
    let (mut start, mut end) = (0, last);
    if let Some(elst) = find(trak, b"edts").and_then(|edts| find(edts, b"elst")) {
        let mut edits = vec![];
        for row in table(elst, if elst[0] == 1 { 5 } else { 3 })? {
            edits.push(if elst[0] == 1 {
                (be64(row, 0)?, be64(row, 8)? as i64)
            } else {
                (be32(row, 0)? as u64, be32(row, 4)? as i32 as i64)
            });
        }
        // Rounded up: the movie clock is usually much coarser.
        let ticks = |d: u64| (d * timescale as u64).div_ceil(movie_scale.max(1) as u64) as i64;
        // A leading gap (media time -1) delays the track.
        let gap: u64 = edits.iter().take_while(|e| e.1 < 0).map(|e| e.0).sum();
        edits.retain(|e| e.1 >= 0);
        ensure!(edits.len() == 1, "the source is already an edit of several parts");
        let (duration, media_time) = edits[0];
        start = media_time - ticks(gap);
        if duration > 0 {
            end = last.min(media_time + ticks(duration));
        }
    }
    Ok(Track {
        kind,
        timescale,
        language: mdhd.get(language_at..language_at + 2).context("truncated mdhd")?.try_into()?,
        geometry: tkhd[geometry..].try_into()?,
        entries,
        samples,
        start,
        end,
    })
}

fn parse_samples(stbl: &[u8], entries: usize) -> Result<Vec<Sample>> {
    let stsz = child(stbl, b"stsz")?;
    let (fixed, count) = (be32(stsz, 4)?, be32(stsz, 8)? as usize);
    let size = |i: usize| if fixed > 0 { Ok(fixed) } else { be32(stsz, 12 + i * 4) };

    let offsets: Vec<u64> = match find(stbl, b"co64") {
        Some(co64) => table(co64, 2)?.iter().map(|row| be64(row, 0)).collect::<Result<_>>()?,
        None => table(child(stbl, b"stco")?, 1)?
            .iter()
            .map(|row| Ok(be32(row, 0)? as u64))
            .collect::<Result<_>>()?,
    };

    let mut samples = Vec::with_capacity(count);
    let chunk_runs = table(child(stbl, b"stsc")?, 3)?;
    for (i, run) in chunk_runs.iter().enumerate() {
        let from = be32(run, 0)? as usize;
        let to = chunk_runs
            .get(i + 1)
            .map_or(Ok(offsets.len() + 1), |next| be32(next, 0).map(|n| n as usize))?;
        let entry = be32(run, 8)?.wrapping_sub(1);
        ensure!((entry as usize) < entries && from >= 1, "bad stsc box");
        for chunk in from..to {
            let mut offset = *offsets.get(chunk - 1).context("bad stsc box")?;
            for _ in 0..be32(run, 4)? {
                if samples.len() == count {
                    break;
                }
                let size = size(samples.len())?;
                samples.push(Sample {
                    offset,
                    size,
                    dts: 0,
                    pts: 0,
                    duration: 0,
                    sync: false,
                    entry,
                });
                offset += size as u64;
            }
        }
    }
    ensure!(samples.len() == count, "bad stsc box");

    let mut dts = 0;
    let mut i = 0;
    for row in table(child(stbl, b"stts")?, 2)? {
        let duration = be32(row, 4)?;
        for sample in samples.iter_mut().skip(i).take(be32(row, 0)? as usize) {
            (sample.dts, sample.pts, sample.duration) = (dts, dts, duration);
            dts += duration as i64;
            i += 1;
        }
    }
    if let Some(ctts) = find(stbl, b"ctts") {
        let mut i = 0;
        for row in table(ctts, 2)? {
            for sample in samples.iter_mut().skip(i).take(be32(row, 0)? as usize) {
                sample.pts += be32(row, 4)? as i32 as i64;
                i += 1;
            }
        }
    }
    match find(stbl, b"stss") {
        // `stps` is QuickTime's list of open-GOP keyframes.
        Some(stss) => {
            for table_box in [Some(stss), find(stbl, b"stps")].into_iter().flatten() {
                for row in table(table_box, 1)? {
                    let index = be32(row, 0)? as usize;
                    samples.get_mut(index.wrapping_sub(1)).context("bad stss box")?.sync = true;
                }
            }
        }
        None => samples.iter_mut().for_each(|s| s.sync = true),
    }
    Ok(samples)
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

/// A track to write: `files[i]` is where the data of `track.samples[i]` lives,
/// as an index into the sources given to [`write`].
pub struct Output {
    pub track: Track,
    pub files: Vec<usize>,
}

struct Chunk {
    track: usize,
    first: usize,
    count: usize,
}

/// Writes a new file, index first so that it can be streamed.
pub fn write(
    path: &Path,
    sources: &[PathBuf],
    tracks: &[Output],
    progress: impl Fn(u64),
) -> Result<()> {
    let quicktime = extension(path) == "mov";
    let brand: &[u8] =
        if quicktime { b"qt  \0\0\x02\0qt  " } else { b"isom\0\0\x02\0isomiso2mp41" };
    let ftyp = boxed(b"ftyp", brand);
    let chunks = interleave(tracks);
    // The offsets do not change the size of the index, so a first pass with
    // dummy ones tells where the data will begin.
    let data = (ftyp.len() + moov(tracks, &chunks, 0).len() + 16) as u64;
    let total: u64 = tracks.iter().flat_map(|t| &t.track.samples).map(|s| s.size as u64).sum();

    let mut out = BufWriter::with_capacity(1 << 20, File::create(path)?);
    out.write_all(&ftyp)?;
    out.write_all(&moov(tracks, &chunks, data))?;
    out.write_all(&1u32.to_be_bytes())?;
    out.write_all(b"mdat")?;
    out.write_all(&(total + 16).to_be_bytes())?;

    let mut files = sources.iter().map(File::open).collect::<std::io::Result<Vec<_>>>()?;
    let mut buffer = vec![];
    let mut done = 0;
    for chunk in &chunks {
        let output = &tracks[chunk.track];
        let mut i = chunk.first;
        while i < chunk.first + chunk.count {
            // Neighbouring samples are read in one go.
            let (file, offset) = (output.files[i], output.track.samples[i].offset);
            let mut size = 0;
            while i < chunk.first + chunk.count
                && output.files[i] == file
                && output.track.samples[i].offset == offset + size
            {
                size += output.track.samples[i].size as u64;
                i += 1;
            }
            buffer.resize(size as usize, 0);
            files[file].seek(SeekFrom::Start(offset))?;
            files[file].read_exact(&mut buffer)?;
            out.write_all(&buffer)?;
            done += size;
            progress(done);
        }
    }
    out.flush()?;
    Ok(())
}

/// Groups samples in half-second chunks, alternating between tracks.
fn interleave(tracks: &[Output]) -> Vec<Chunk> {
    let mut chunks = vec![];
    let mut next = vec![0; tracks.len()];
    let time = |t: usize, i: usize| {
        let track = &tracks[t].track;
        track.samples.get(i).map(|s| s.dts as f64 / track.timescale as f64)
    };
    while let Some((t, start)) = (0..tracks.len())
        .filter_map(|t| Some((t, time(t, next[t])?)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
    {
        let first = next[t];
        let entry = tracks[t].track.samples[first].entry;
        while time(t, next[t]).is_some_and(|now| now < start + 0.5)
            && tracks[t].track.samples[next[t]].entry == entry
        {
            next[t] += 1;
        }
        next[t] = next[t].max(first + 1);
        chunks.push(Chunk { track: t, first, count: next[t] - first });
    }
    chunks
}

fn boxed(name: &Name, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(body.len() + 8);
    out.extend((body.len() as u32 + 8).to_be_bytes());
    out.extend(name);
    out.extend(body);
    out
}

/// A box made of 32-bit fields, version and flags included.
fn words(name: &Name, fields: &[u32]) -> Vec<u8> {
    boxed(name, &fields.iter().flat_map(|f| f.to_be_bytes()).collect::<Vec<_>>())
}

/// A run-length encoded table box.
fn runs(name: &Name, version: u32, values: impl Iterator<Item = u32>) -> Vec<u8> {
    let mut rows: Vec<[u32; 2]> = vec![];
    for value in values {
        match rows.last_mut() {
            Some(row) if row[1] == value => row[0] += 1,
            _ => rows.push([1, value]),
        }
    }
    let mut fields = vec![version << 24, rows.len() as u32];
    fields.extend(rows.as_flattened());
    words(name, &fields)
}

const MOVIE_SCALE: u32 = 90_000;

fn moov(tracks: &[Output], chunks: &[Chunk], mut offset: u64) -> Vec<u8> {
    let mut offsets = vec![vec![]; tracks.len()];
    for chunk in chunks {
        offsets[chunk.track].push(offset);
        let samples = &tracks[chunk.track].track.samples[chunk.first..chunk.first + chunk.count];
        offset += samples.iter().map(|s| s.size as u64).sum::<u64>();
    }
    let movie_time =
        |t: &Track| ((t.end - t.start) as u128 * MOVIE_SCALE as u128 / t.timescale as u128) as u64;
    let longest = tracks.iter().map(|t| movie_time(&t.track)).max().unwrap_or(0);

    let mut mvhd = vec![1 << 24, 0, 0, 0, 0, MOVIE_SCALE, (longest >> 32) as u32, longest as u32];
    mvhd.extend([0x10000, 0x1000000, 0, 0]); // normal speed, full volume
    mvhd.extend([0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000]); // no transformation
    mvhd.extend([0, 0, 0, 0, 0, 0, tracks.len() as u32 + 1]);
    let mut body = words(b"mvhd", &mvhd);
    for (t, output) in tracks.iter().enumerate() {
        let chunks: Vec<&Chunk> = chunks.iter().filter(|c| c.track == t).collect();
        body.extend(trak(
            &output.track,
            t as u32 + 1,
            movie_time(&output.track),
            &chunks,
            &offsets[t],
        ));
    }
    boxed(b"moov", &body)
}

fn trak(track: &Track, id: u32, duration: u64, chunks: &[&Chunk], offsets: &[u64]) -> Vec<u8> {
    let split = |x: u64| [(x >> 32) as u32, x as u32];
    let sound = &track.kind == b"soun";
    let [high, low] = split(duration);

    let mut tkhd: Vec<u8> = [(1 << 24) | 3, 0, 0, 0, 0, id, 0, high, low, 0, 0, 0]
        .iter()
        .flat_map(|f: &u32| f.to_be_bytes())
        .collect();
    tkhd.extend(if sound { [1, 0, 0, 0] } else { [0; 4] }); // volume
    tkhd.extend(track.geometry);

    let [start_high, start_low] = split(track.start as u64);
    let elst = words(b"elst", &[1 << 24, 1, high, low, start_high, start_low, 0x10000]);

    let media: u64 = track.samples.iter().map(|s| s.duration as u64).sum();
    let [media_high, media_low] = split(media);
    let mut mdhd: Vec<u8> = [1 << 24, 0, 0, 0, 0, track.timescale, media_high, media_low]
        .iter()
        .flat_map(|f: &u32| f.to_be_bytes())
        .collect();
    mdhd.extend(track.language);
    mdhd.extend([0, 0]);

    let mut hdlr = vec![0; 8];
    hdlr.extend(track.kind);
    hdlr.extend([0; 13]);

    let mut stsd = [0, track.entries.len() as u32].map(u32::to_be_bytes).concat();
    stsd.extend(track.entries.concat());

    let mut stsc: Vec<[u32; 3]> = vec![];
    for (i, chunk) in chunks.iter().enumerate() {
        let row = [i as u32 + 1, chunk.count as u32, track.samples[chunk.first].entry + 1];
        if stsc.last().is_none_or(|last| last[1..] != row[1..]) {
            stsc.push(row);
        }
    }
    let mut stsc_fields = vec![0, stsc.len() as u32];
    stsc_fields.extend(stsc.as_flattened());

    let mut stsz = vec![0, 0, track.samples.len() as u32];
    stsz.extend(track.samples.iter().map(|s| s.size));
    let mut co64 = vec![0, offsets.len() as u32];
    co64.extend(offsets.iter().flat_map(|o| split(*o)));

    let mut stbl = boxed(b"stsd", &stsd);
    stbl.extend(runs(b"stts", 0, track.samples.iter().map(|s| s.duration)));
    if track.samples.iter().any(|s| s.pts != s.dts) {
        stbl.extend(runs(b"ctts", 0, track.samples.iter().map(|s| (s.pts - s.dts) as u32)));
    }
    if track.samples.iter().any(|s| !s.sync) {
        let sync = (1u32..).zip(&track.samples).filter(|(_, s)| s.sync).map(|(i, _)| i);
        let sync: Vec<u32> = sync.collect();
        stbl.extend(words(b"stss", &[&[0, sync.len() as u32], sync.as_slice()].concat()));
    }
    if sound {
        // Every AAC frame needs the one before it. Without this group Apple's
        // players assume the encoder delay is not in the edit list, skip it
        // twice and play the sound 44 ms early.
        let roll = u32::from_be_bytes(*b"roll");
        let mut sgpd = words(b"sgpd", &[1 << 24, roll, 2, 1]);
        sgpd.extend((-1i16).to_be_bytes());
        sgpd[3] += 2;
        stbl.extend(sgpd);
        stbl.extend(words(b"sbgp", &[0, roll, 1, track.samples.len() as u32, 1]));
    }
    stbl.extend(words(b"stsc", &stsc_fields));
    stbl.extend(words(b"stsz", &stsz));
    stbl.extend(words(b"co64", &co64));

    let header = if sound { words(b"smhd", &[0, 0]) } else { words(b"vmhd", &[1, 0, 0]) };
    let dref = [words(b"dref", &[0, 1]), words(b"url ", &[1])].concat();
    let dref = [&(dref.len() as u32).to_be_bytes(), &dref[4..]].concat();
    let minf = [header, boxed(b"dinf", &dref), boxed(b"stbl", &stbl)].concat();
    let mdia = [boxed(b"mdhd", &mdhd), boxed(b"hdlr", &hdlr), boxed(b"minf", &minf)].concat();
    let body = [boxed(b"tkhd", &tkhd), boxed(b"edts", &elst), boxed(b"mdia", &mdia)].concat();
    boxed(b"trak", &body)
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
        write(&path, &[source], &[output], |_| {}).unwrap();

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
    fn sound_declares_its_preroll() {
        let sample =
            Sample { offset: 0, size: 1, dts: 0, pts: 0, duration: 1024, sync: true, entry: 0 };
        let track = Track {
            kind: *b"soun",
            timescale: 48_000,
            language: [0; 2],
            geometry: [0; 44],
            entries: vec![boxed(b"mp4a", &[0; 28])],
            samples: vec![sample; 3],
            start: 2112,
            end: 3072,
        };
        let trak = trak(&track, 1, 0, &[], &[]);
        let has = |bytes: &[u8]| trak.windows(bytes.len()).any(|w| w == bytes);
        assert!(has(b"sgpd\x01\0\0\0roll\0\0\0\x02\0\0\0\x01\xff\xff"), "one frame of pre-roll");
        assert!(has(b"sbgp\0\0\0\0roll\0\0\0\x01\0\0\0\x03\0\0\0\x01"), "for all three");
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
        assert_eq!(be32(&stripped, 0).unwrap() as usize, stripped.len());
        let names: Vec<Name> = boxes(&stripped[86..]).map(|(name, _)| name).collect();
        assert_eq!(names, [*b"hvcC", *b"colr"]);
    }
}
