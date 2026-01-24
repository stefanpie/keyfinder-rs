# keyfinder-rs

A command-line tool that mirrors libkeyfinder's musical key detection pipeline, implemented in Rust.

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
