# keyfinder-rs

A command-line tool that mirrors libkeyfinder's key detection algorithms, implemented in Rust.

## Usage

```bash
cargo run --release -- --help
```

Typical workflow:

```bash
# Detect keys for two files, show progress, use four workers, and rename files with the detected key tag.
cargo run --release -- --progress --jobs 4 --rename-with-key track1.mp3 track2.wav
```

This will process `track1.mp3` and `track2.wav`, displaying progress, printing a table summary of detected keys, and renaming the files to include the detected key (e.g., `track1 - Am.mp3`).

You can just do analysis without renaming by omitting the `--rename-with-key` flag:

```bash
cargo run --release -- --jobs 4 track1.mp3 track2.wav > results.txt
```

Here is how youn might process a whole directory of audio files:

```bash
cargo run --release -- --progress --jobs 8 folder_with_audio_files/*.mp3
``` 

## Notable flags

- `--progress`: show per-file progress.
- `--jobs <N>`: process up to N files concurrently.
- `--rename-with-key`: append the detected key tag (e.g., ` - Am`) to each successfully processed filename.
- `--json`: emit machine-readable JSON instead of the table format.

## Notes

- Supports audio files also supported by [Symphonia](https://github.com/pdeljanov/Symphonia).
- Run with `cargo run --release` for the best performance.

## Interpreting detection results

The detector removes DC with a 5 Hz high-pass filter and carries the centered
FIR filter across chunks. Only the recording boundaries receive zero padding.
These changes can produce different keys from earlier versions and libkeyfinder.

Use `--json` for the evidence behind a result.

- `similarity` is the highest cosine similarity across 24 key profiles. Earlier
  versions called this value `confidence`.
- `relative_margin` is the gap between the top two similarities divided by the best.
- `tonal_strength` measures how much spectral energy lies in the analysis band,
  discounting flat spectra and energy concentrated in a single peak.
- `consistency` is the share of chroma magnitude in eight-hop sections that
  agree with the global key. A track fitting in one section gives no independent
  check of agreement.
- `alternatives` lists the remaining positive-scoring profiles in descending
  order. For an unknown key it includes the highest-scoring candidate too.

Confidence equals similarity times the geometric mean of relative margin,
tonal strength and consistency. It is an uncalibrated heuristic on a 0–1 scale.
Revisit any thresholds based on the old score.

Constant audio returns `Silence`. The detector returns `Unknown` if the estimated
retained energy fraction is below 0.001, tonal strength is below 0.2, or relative
margin is below 0.001. These provisional cutoffs were tested on synthetic signals.
Both outcomes have zero confidence and skip automatic renaming.

**Warning** — For detected musical keys, `--rename-with-key` can overwrite an
existing destination file. Check for collisions before using it.

## Stereo analysis

Stereo analysis is the default. Use `--mono` to average the channels before
filtering and reduce CPU use. The explicit `--stereo` flag remains supported.
The two flags are mutually exclusive.

```sh
cargo run --release -- --json track.wav
```

For two-channel files this filters each channel independently and averages
the two FFT magnitude spectra before chroma extraction. It costs extra CPU.
Mono files are unchanged and files with more than two channels still use
a mono downmix. In Rust, use `KeyFinder::new().with_stereo(false)` to force
mono analysis of files and streams. The `detect_samples` method still expects mono samples.

## Benchmarking changes

Save a copy of the release binary before editing, then rebuild and compare
both binaries on the same files. The script measures median end-to-end time
over three runs per mode, including decoding and JSON output. It stops if
a file fails or the JSON differs. It never requests renaming.

```sh
python3 benches/compare_cli.py --jobs 4 ./baseline target/release/keyfinder-rs tracks/*.mp3
```

Use `--jobs 1` for single-worker measurements. For batches, try several worker
counts on the storage device you normally use.

## Pipelined decoding

Use `--pipeline` to decode the next audio packets while analyzing the previous
ones. This can shorten the wait for a single track, especially with stereo
analysis. It is off by default.

```sh
cargo run --release -- --pipeline track.mp3
```

Each active file uses one additional decoder thread. A bounded queue holds
up to two batches of decoded samples. Analysis still processes packets in
order and reports progress for each packet. The decoder can read ahead, so a
stream may have advanced further if analysis fails. The Rust equivalent is
`KeyFinder::new().with_pipeline(true)` for file and stream detection.

When processing many tracks, the additional threads can compete with file
workers for CPU time. Compare both modes at your usual worker count with
the same binary and files.

```sh
python3 benches/compare_cli.py --pipeline --jobs 4 target/release/keyfinder-rs target/release/keyfinder-rs tracks/*.mp3
```
