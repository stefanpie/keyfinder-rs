use std::collections::HashMap;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread;

use anyhow::{Context, Result, anyhow};
use clap::Parser;
use keyfinder_rs::{AudioStream, KeyDetection, KeyFinder, KeyMode, ProgressUpdate};
use rayon::{ThreadPoolBuilder, prelude::*};
use serde::Serialize;

#[derive(Parser, Debug)]
#[command(author, version, about = "Detect musical keys from audio files")]
struct Cli {
    /// Audio files to analyse.
    #[arg(required = true, value_name = "FILE")]
    files: Vec<PathBuf>,

    /// Emit JSON instead of a human-readable table.
    #[arg(long, default_value_t = false)]
    json: bool,

    /// Average channels before analysis, using less CPU on stereo files.
    #[arg(long, conflicts_with = "stereo")]
    mono: bool,

    /// Analyze stereo channels independently and combine magnitudes (default).
    #[arg(long)]
    stereo: bool,

    /// Overlap decoding and analysis using an extra thread per active file.
    #[arg(long)]
    pipeline: bool,

    /// Print incremental progress while processing each track.
    #[arg(long, default_value_t = false)]
    progress: bool,

    /// Maximum number of files to process in parallel (default: 1).
    #[arg(short = 'j', long = "jobs", default_value_t = 1)]
    jobs: usize,

    /// Rename files to append the detected key tag (e.g. "Track - Am.wav").
    #[arg(long, default_value_t = false)]
    rename_with_key: bool,
}

#[derive(Serialize)]
struct Candidate {
    key: String,
    similarity: f64,
}

#[derive(Serialize)]
struct Evidence {
    similarity: f64,
    relative_margin: f64,
    tonal_strength: f64,
    consistency: f64,
    alternatives: Vec<Candidate>,
}

#[derive(Serialize)]
struct JsonOutput {
    file: String,
    status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    key: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    key_tag: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mode: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    confidence: Option<f64>,
    #[serde(flatten)]
    evidence: Option<Evidence>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    let finder = KeyFinder::new()
        .with_stereo(!cli.mono)
        .with_pipeline(cli.pipeline);
    let jobs = cli.jobs.max(1);
    let mut results = if jobs == 1 {
        process_files_sequential(&cli.files, cli.progress, &finder)
    } else {
        process_files_parallel(&cli.files, jobs, cli.progress, &finder)?
    };

    if cli.rename_with_key {
        apply_renames(&mut results)?;
    }

    if cli.json {
        print_json(&results)?;
    } else {
        print_table(&results);
    }

    // if let Some(err) = results.iter().find_map(|(_, res)| res.as_ref().err()) {
    //     return Err(anyhow!(err.to_string()));
    // }

    Ok(())
}

fn analyse_file(finder: &KeyFinder, path: &PathBuf, show_progress: bool) -> Result<KeyDetection> {
    if show_progress {
        let mut stream = AudioStream::open(path)?;
        let label = path
            .file_name()
            .and_then(|name| name.to_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| path.display().to_string());
        let mut printer = ProgressPrinter::new(label, stream.total_samples(), stream.sample_rate());
        let result = {
            let mut progress_cb = |update: ProgressUpdate| printer.update(update);
            finder.detect_stream_with_progress(&mut stream, Some(&mut progress_cb))
        };
        printer.finish();
        result
    } else {
        finder.detect_file(path)
    }
}

fn print_table(results: &[(PathBuf, Result<KeyDetection>)]) {
    let mut name_width = 4usize; // len("File")
    for (path, _) in results {
        name_width = name_width.max(path.display().to_string().len());
    }
    println!(
        "{:<width$}  {:<6}  {:<6}  {:<6}  {:<10}  Status",
        "File",
        "Tag",
        "Key",
        "Mode",
        "Confidence",
        width = name_width
    );
    for (path, result) in results {
        match result {
            Ok(detection) => println!(
                "{:<width$}  {:<6}  {:<6}  {:<6}  {:<10.4}  ok",
                path.display(),
                detection.key.tag(),
                detection.key.label(),
                detection.key.mode().as_str(),
                detection.confidence,
                width = name_width
            ),
            Err(_err) => println!(
                "{:<width$}  {:<6}  {:<6}  {:<6}  {:<10}  failed",
                path.display(),
                "--",
                "--",
                "--",
                "--",
                width = name_width
            ),
        }
    }
}

fn print_json(results: &[(PathBuf, Result<KeyDetection>)]) -> Result<()> {
    let payload: Vec<JsonOutput> = results
        .iter()
        .map(|(path, result)| match result {
            Ok(detection) => JsonOutput {
                file: path.display().to_string(),
                status: "ok".to_string(),
                key: Some(detection.key.label()),
                key_tag: Some(detection.key.tag()),
                mode: Some(detection.key.mode().as_str()),
                confidence: Some(detection.confidence),
                evidence: Some(Evidence {
                    similarity: detection.similarity,
                    relative_margin: detection.relative_margin,
                    tonal_strength: detection.tonal_strength,
                    consistency: detection.consistency,
                    alternatives: detection
                        .scores
                        .iter()
                        .filter(|(key, score)| *key != detection.key && *score > 0.0)
                        .map(|(key, score)| Candidate {
                            key: key.tag(),
                            similarity: *score,
                        })
                        .collect(),
                }),
                error: None,
            },
            Err(err) => JsonOutput {
                file: path.display().to_string(),
                status: format!("failed: {}", err),
                key: None,
                key_tag: None,
                mode: None,
                confidence: None,
                evidence: None,
                error: Some(err.to_string()),
            },
        })
        .collect();
    println!("{}", serde_json::to_string_pretty(&payload)?);
    Ok(())
}

fn process_files_sequential(
    files: &[PathBuf],
    show_progress: bool,
    finder: &KeyFinder,
) -> Vec<(PathBuf, Result<KeyDetection>)> {
    files
        .iter()
        .map(|path| {
            let path_buf = path.clone();
            let detection = analyse_file(finder, path, show_progress)
                .with_context(|| format!("failed processing {}", path.display()));
            (path_buf, detection)
        })
        .collect()
}

fn apply_renames(results: &mut [(PathBuf, Result<KeyDetection>)]) -> Result<()> {
    for (path, detection) in results.iter_mut() {
        if let Ok(det) = detection {
            if matches!(det.key.mode(), KeyMode::Silence | KeyMode::Unknown) {
                continue;
            }
            let tag = det.key.tag();
            rename_file_with_tag(path, &tag)?;
        }
    }
    Ok(())
}

fn process_files_parallel(
    files: &[PathBuf],
    jobs: usize,
    show_progress: bool,
    finder: &KeyFinder,
) -> Result<Vec<(PathBuf, Result<KeyDetection>)>> {
    ThreadPoolBuilder::new()
        .num_threads(jobs)
        .build()
        .context("failed to create thread pool")?
        .install(|| {
            if show_progress {
                process_files_parallel_with_progress(finder, files)
            } else {
                Ok(files
                    .par_iter()
                    .map(|path| {
                        let path_buf = path.clone();
                        let detection = analyse_file(finder, path, false)
                            .with_context(|| format!("failed processing {}", path.display()));
                        (path_buf, detection)
                    })
                    .collect())
            }
        })
}

fn rename_file_with_tag(path: &mut PathBuf, tag: &str) -> Result<()> {
    if tag.is_empty() {
        return Ok(());
    }
    let parent = path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let stem = path
        .file_stem()
        .ok_or_else(|| anyhow!("Cannot determine file name for {}", path.display()))?;
    let mut new_name = OsString::from(stem);
    new_name.push(OsStr::new(" - "));
    new_name.push(OsStr::new(tag));
    if let Some(ext) = path.extension() {
        new_name.push(OsStr::new("."));
        new_name.push(ext);
    }
    let new_path = parent.join(&new_name);
    if new_path == *path {
        return Ok(());
    }
    fs::rename(&path, &new_path).with_context(|| format!("failed to rename {}", path.display()))?;
    *path = new_path;
    Ok(())
}

fn process_files_parallel_with_progress(
    finder: &KeyFinder,
    files: &[PathBuf],
) -> Result<Vec<(PathBuf, Result<KeyDetection>)>> {
    let (tx, rx) = mpsc::channel();
    let logger_handle = thread::spawn(move || run_progress_logger(rx));

    let results: Vec<_> = files
        .par_iter()
        .map_init(
            || tx.clone(),
            |tx, path| {
                let path_buf = path.clone();
                let detection = analyse_file_with_channel(finder, path, tx)
                    .with_context(|| format!("failed processing {}", path.display()));
                (path_buf, detection)
            },
        )
        .collect();

    drop(tx);
    let _ = logger_handle.join();
    Ok(results)
}

enum ProgressMessage {
    Init {
        label: String,
        total_samples: Option<u64>,
        sample_rate: u32,
    },
    Update {
        label: String,
        processed: u64,
        total_samples: Option<u64>,
    },
    Finish {
        label: String,
    },
}

fn analyse_file_with_channel(
    finder: &KeyFinder,
    path: &PathBuf,
    tx: &mpsc::Sender<ProgressMessage>,
) -> Result<KeyDetection> {
    let mut stream = AudioStream::open(path)?;
    let label = path
        .file_name()
        .and_then(|name| name.to_str())
        .map(|s| s.to_string())
        .unwrap_or_else(|| path.display().to_string());

    let _ = tx.send(ProgressMessage::Init {
        label: label.clone(),
        total_samples: stream.total_samples(),
        sample_rate: stream.sample_rate(),
    });

    let progress_tx = tx.clone();
    let label_for_updates = label.clone();
    let mut progress_cb = move |update: ProgressUpdate| {
        let _ = progress_tx.send(ProgressMessage::Update {
            label: label_for_updates.clone(),
            processed: update.processed_samples,
            total_samples: update.total_samples,
        });
    };

    let result = finder.detect_stream_with_progress(&mut stream, Some(&mut progress_cb));
    let _ = tx.send(ProgressMessage::Finish { label });
    result
}

fn run_progress_logger(rx: mpsc::Receiver<ProgressMessage>) {
    let mut display = ProgressDisplay::new();
    let mut states: HashMap<String, SingleLineProgress> = HashMap::new();
    while let Ok(message) = rx.recv() {
        match message {
            ProgressMessage::Init {
                label,
                total_samples,
                sample_rate,
            } => {
                states.insert(
                    label.clone(),
                    SingleLineProgress::new(label.clone(), total_samples, sample_rate),
                );
                display.set_status(&label, Some("[starting]".to_string()));
            }
            ProgressMessage::Update {
                label,
                processed,
                total_samples,
            } => {
                if let Some(printer) = states.get_mut(&label)
                    && let Some(msg) = printer.line_for(ProgressUpdate {
                        processed_samples: processed,
                        total_samples,
                    })
                {
                    display.set_status(&label, Some(msg));
                }
            }
            ProgressMessage::Finish { label } => {
                states.remove(&label);
                display.set_status(&label, Some(format!("[{}] done", label)));
            }
        }
    }
    display.teardown();
}

struct SingleLineProgress {
    label: String,
    total_samples: Option<u64>,
    sample_rate: u32,
    last_percent: f64,
    last_seconds: f64,
}

impl SingleLineProgress {
    fn new(label: String, total_samples: Option<u64>, sample_rate: u32) -> Self {
        Self {
            label,
            total_samples,
            sample_rate,
            last_percent: -1.0,
            last_seconds: -1.0,
        }
    }

    fn line_for(&mut self, update: ProgressUpdate) -> Option<String> {
        if let Some(total) = self.total_samples {
            if total == 0 {
                return Some(format!("[{}] waiting…", self.label));
            }
            let clamped = update.processed_samples.min(total);
            let percent = (clamped as f64 / total as f64) * 100.0;
            if percent - self.last_percent < 1.0 && clamped < total {
                return None;
            }
            self.last_percent = percent;
            Some(format!(
                "[{}] {:5.1}% ({}/{})",
                self.label,
                percent.min(100.0),
                clamped,
                total
            ))
        } else {
            if self.sample_rate == 0 {
                return None;
            }
            let seconds = update.processed_samples as f64 / self.sample_rate as f64;
            if seconds - self.last_seconds < 0.5 {
                return None;
            }
            self.last_seconds = seconds;
            Some(format!("[{}] {:.1}s processed", self.label, seconds))
        }
    }

    fn label(&self) -> &str {
        &self.label
    }
}

struct ProgressPrinter {
    formatter: SingleLineProgress,
}

impl ProgressPrinter {
    fn new(label: String, total_samples: Option<u64>, sample_rate: u32) -> Self {
        Self {
            formatter: SingleLineProgress::new(label, total_samples, sample_rate),
        }
    }

    fn update(&mut self, update: ProgressUpdate) {
        if let Some(line) = self.formatter.line_for(update) {
            eprintln!("{}", line);
        }
    }

    fn finish(&mut self) {
        eprintln!("[{}] done", self.formatter.label());
    }
}

struct ProgressDisplay {
    order: Vec<String>,
    statuses: HashMap<String, String>,
    rendered_lines: usize,
}

impl ProgressDisplay {
    fn new() -> Self {
        Self {
            order: Vec::new(),
            statuses: HashMap::new(),
            rendered_lines: 0,
        }
    }

    fn ensure_label(&mut self, label: &str) {
        if !self.statuses.contains_key(label) {
            self.order.push(label.to_string());
            self.statuses.insert(label.to_string(), String::new());
        }
    }

    fn set_status(&mut self, label: &str, status: Option<String>) {
        self.ensure_label(label);
        let Some(status) = status else {
            return;
        };
        if let Some(entry) = self.statuses.get_mut(label) {
            *entry = status;
        }
        self.render();
    }

    fn render(&mut self) {
        if self.rendered_lines > 0 {
            eprint!("\x1b[{}A", self.rendered_lines);
        }
        for label in &self.order {
            let line = self.statuses.get(label).map(|s| s.as_str()).unwrap_or("");
            eprint!("\r\x1b[K{}\n", line);
        }
        let _ = io::stderr().flush();
        self.rendered_lines = self.order.len();
    }

    fn teardown(&mut self) {
        if self.rendered_lines > 0 {
            eprintln!();
            let _ = io::stderr().flush();
            self.rendered_lines = 0;
        }
    }
}
