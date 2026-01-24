use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow};
use symphonia::{
    core::{
        audio::SampleBuffer,
        codecs::{Decoder, DecoderOptions},
        errors::Error as SymphoniaError,
        formats::{FormatOptions, FormatReader},
        io::MediaSourceStream,
        meta::MetadataOptions,
        probe::Hint,
    },
    default::{get_codecs, get_probe},
};

/// Streaming audio decoder that yields monophonic sample blocks.
pub struct AudioStream {
    format: Box<dyn FormatReader>,
    decoder: Box<dyn Decoder>,
    pub source: PathBuf,
    track_id: u32,
    sample_rate: u32,
    channels: usize,
    total_samples: Option<u64>,
}

impl AudioStream {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file =
            File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
        let mss = MediaSourceStream::new(Box::new(file), Default::default());

        let mut hint = Hint::new();
        if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            hint.with_extension(ext);
        }

        let probed = get_probe()
            .format(
                &hint,
                mss,
                &FormatOptions::default(),
                &MetadataOptions::default(),
            )
            .context("failed to probe audio container")?;

        let format = probed.format;
        let (track_id, codec_params) = {
            let track = format
                .default_track()
                .ok_or_else(|| anyhow!("no primary audio track found"))?;
            (track.id, track.codec_params.clone())
        };
        let sample_rate = codec_params
            .sample_rate
            .ok_or_else(|| anyhow!("missing track sample rate"))?;
        let channels = codec_params
            .channels
            .ok_or_else(|| anyhow!("missing channel layout"))?
            .count();

        let decoder = get_codecs()
            .make(&codec_params, &DecoderOptions::default())
            .context("failed to create decoder")?;

        Ok(AudioStream {
            format,
            decoder,
            source: path.to_path_buf(),
            track_id,
            sample_rate,
            channels,
            total_samples: codec_params.n_frames,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    pub fn total_samples(&self) -> Option<u64> {
        self.total_samples
    }

    /// Decode the next block of mono samples. Returns `Ok(None)` at EOF.
    pub fn next_mono_block(&mut self) -> Result<Option<Vec<f64>>> {
        loop {
            match self.format.next_packet() {
                Ok(packet) => {
                    if packet.track_id() != self.track_id {
                        continue;
                    }

                    let decoded = match self.decoder.decode(&packet) {
                        Ok(audio_buffer) => audio_buffer,
                        Err(SymphoniaError::IoError(err))
                            if err.kind() == std::io::ErrorKind::UnexpectedEof =>
                        {
                            return Ok(None);
                        }
                        Err(SymphoniaError::ResetRequired) => {
                            self.decoder.reset();
                            continue;
                        }
                        Err(err) => return Err(err).context("failed decoding audio frame"),
                    };

                    let mut buf =
                        SampleBuffer::<f32>::new(decoded.capacity() as u64, *decoded.spec());
                    buf.copy_interleaved_ref(decoded);
                    let mono = samples_to_mono(buf.samples(), self.channels);

                    if mono.is_empty() {
                        continue;
                    }

                    return Ok(Some(mono));
                }
                Err(SymphoniaError::IoError(err))
                    if err.kind() == std::io::ErrorKind::UnexpectedEof =>
                {
                    return Ok(None);
                }
                Err(SymphoniaError::ResetRequired) => {
                    self.decoder.reset();
                }
                Err(err) => return Err(err).context("failed reading audio packet"),
            }
        }
    }
}

fn samples_to_mono(samples: &[f32], channels: usize) -> Vec<f64> {
    if channels <= 1 {
        return samples.iter().map(|s| *s as f64).collect();
    }
    let mut mono = Vec::with_capacity(samples.len() / channels + 1);
    for frame in samples.chunks(channels) {
        let sum: f64 = frame.iter().map(|s| *s as f64).sum();
        mono.push(sum / channels as f64);
    }
    mono
}
