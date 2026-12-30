# tightcut

Removes silences and filler words ("ehm", "eee", "mmm") from a video, on your own machine. No cloud, no account.

- **It listens to the sound, not to a transcript.** Pauses and hesitations are found directly in the audio, so cuts land where the voice stops.
- **It does not degrade the picture.** The original frames are copied; only the few between a cut and the next keyframe are encoded again.
- **Picture and sound stay together.** Audio is cut to the sample, and the picture is never more than half a frame away from it, however many cuts there are.
- **It is fast.** A 49-minute 4K HDR episode takes 3 min 42 s on an Apple M4, everything included.

## Install

You need [ffmpeg](https://ffmpeg.org) 7 or later, [Rust](https://rustup.rs) 1.91 or later, CMake and a C++ compiler. On a Mac:

```bash
brew install ffmpeg cmake rust
cargo install --locked --git https://github.com/AndreaGiulianini/tightcut
```

| | Finding fillers | Encoding |
| --- | --- | --- |
| Apple Silicon | GPU | VideoToolbox |
| NVIDIA, with `--features cuda` and the CUDA toolkit | GPU | NVENC |
| Anything else | CPU, slower | x264 / x265 |

It is developed on Apple Silicon, and the tests run on Linux and Windows too. On the CPU, finding the fillers in 10 minutes of sound takes about 3 and a half minutes. The CUDA build compiles, but has not been tried on a real card.

The first run downloads the filler model (2.3 GB, 1.2 GB once stored) to `~/.cache/tightcut`.

## Use

```bash
tightcut video.mov                    # writes video.cut.mov
tightcut video.mov --dry-run          # only lists the cuts
tightcut video.mov --max-silence 0.3  # tighter pace
```

The analysis is remembered, so trying other settings on the same file takes no time.

| Option | Default | |
| --- | --- | --- |
| `-o, --output` | `<input>.cut.<ext>` | Output file, replaced if it exists. |
| `--max-silence` | `0.5` | Pauses longer than this many seconds are shortened. |
| `--pad` | `0.08` | Silence left on each side of a cut, in seconds. |
| `--no-fillers` | | Cut only silences. |
| `--aggressive` | | Also cut discourse markers next to a pause (*cioè, tipo, diciamo, praticamente, insomma, boh, ecco, appunto, comunque, allora*). Downloads a speech recogniser (740 MB). |
| `--markers` | the list above | With `--aggressive`, the words to look for, separated by commas. |
| `--full` | | Encode the whole video again. Slower; for players or editors that dislike the default output. |
| `--encoder` | `auto` | `videotoolbox`, `nvenc` or `software`. |
| `--dry-run` | | Show the cuts without making them. |
| `--json` | | Print cuts and kept parts as JSON, for other programs. |
| `--no-cache` | | Analyse the file again. |
| `-q, --quiet` | | Only print errors. |

Input can be anything ffmpeg reads, audio files included. H.264 and HEVC video (4:2:0) is copied, with constant or variable frame rate; other formats are encoded again automatically. Only the first audio track is used.

## How it works

1. **Pauses**: [Silero VAD](https://github.com/snakers4/silero-vad) 6.3 tells where nobody is speaking, then the signal level refines the edges and protects laughter and music.
2. **Fillers**: [wav2vecbert2-filledPause](https://huggingface.co/classla/wav2vecbert2-filledPause) labels every 20 ms of audio as hesitation or not. A filler is removed together with the short silences around it.
3. **Markers** (`--aggressive`): [Parakeet Ultra](https://huggingface.co/handy-computer/parakeet-ultra-gguf) transcribes the speech, in any of 25 European languages.
4. **Cut**: ffmpeg decodes, and encodes the frames that cannot be copied. tightcut joins everything in an MP4/MOV file it writes itself, because ffmpeg cannot join frames with different codec parameters without damaging them.

| File | |
| --- | --- |
| `main.rs`, `ui.rs` | Options and messages |
| `analysis.rs` | Runs the models below on the audio |
| `vad.rs` | Pauses |
| `fillers.rs`, `fbank.rs` | Filled-pause model and its audio features |
| `words.rs` | Discourse markers |
| `models.rs`, `cache.rs` | Downloaded models and past analyses |
| `plan.rs` | What to cut, and which frames to show |
| `render.rs`, `smart.rs` | The output: encoded in full, or copying frames |
| `splice.rs` | Joins the audio |
| `mp4.rs` | Reads and writes the container |
| `media.rs`, `encoder.rs`, `temp.rs` | ffmpeg, its encoders, temporary files |

## How good it is

Version 1 looked for gaps between the words transcribed by Whisper. The two versions on the same 40 minutes of Italian podcasts, comparing a transcript of the audio before and after the cuts:

| | Version 1 | Version 2 |
| --- | --- | --- |
| Words lost at the cuts | 69 | 10 |
| Words altered at the cuts | 29 | 5 |
| Hesitations left, of 142 | 120 | 4 |
| Time removed | 122 s | 147 s |

Hesitations were counted by the same model that removes them, so that row flatters version 2.

Time for whole 4K episodes on an Apple M4, first run:

| Source | Length | Time | Frames copied |
| --- | --- | --- | --- |
| HEVC 10-bit HDR, 30 fps | 49:26 | 3:42 | 96% |
| H.264, 24 fps | 39:48 | 3:00 | 95% |

## Limits

- Now and then a short vowel, such as the Italian "è", is taken for a hesitation. Check the result before publishing.
- The filler model was trained on Slovenian. It has only been checked here on Italian.
- H.264 with open GOPs, common in TV recordings, is encoded again in full on a Mac.
- Dolby Vision metadata is dropped; the video stays HDR (tested with HLG, the iPhone's format).

## Development

```bash
cargo test
cargo clippy --all-targets
```

The tests need ffmpeg: some cut a clip whose frames are numbered, and check that the right ones come out.

## Licence

MIT. The models have their own: Silero VAD is MIT (included, see [`assets`](assets)), wav2vecbert2-filledPause is Apache 2.0, Parakeet Ultra is CC BY 4.0.
