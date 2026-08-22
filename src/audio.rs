use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow};
use symphonia::{
    core::{
        codecs::audio::{AudioDecoder, AudioDecoderOptions},
        errors::Error as SymphoniaError,
        formats::probe::Hint,
        formats::{FormatOptions, FormatReader, TrackType},
        io::MediaSourceStream,
        meta::MetadataOptions,
    },
    default::{get_codecs, get_probe},
};

/// Streaming audio decoder that yields monophonic sample blocks.
pub struct AudioStream {
    format: Box<dyn FormatReader>,
    decoder: Box<dyn AudioDecoder>,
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

        let format = get_probe()
            .probe(
                &hint,
                mss,
                FormatOptions::default(),
                MetadataOptions::default(),
            )
            .context("failed to probe audio container")?;

        let (track_id, codec_params, total_samples) = {
            let track = format
                .default_track(TrackType::Audio)
                .ok_or_else(|| anyhow!("no primary audio track found"))?;
            let codec_params = track
                .codec_params
                .as_ref()
                .and_then(|params| params.audio())
                .ok_or_else(|| anyhow!("primary track has no audio codec parameters"))?
                .clone();
            (track.id, codec_params, track.num_frames)
        };
        let sample_rate = codec_params
            .sample_rate
            .ok_or_else(|| anyhow!("missing track sample rate"))?;
        let channels = codec_params
            .channels
            .as_ref()
            .ok_or_else(|| anyhow!("missing channel layout"))?
            .count();

        let decoder = get_codecs()
            .make_audio_decoder(&codec_params, &AudioDecoderOptions::default())
            .context("failed to create decoder")?;

        Ok(AudioStream {
            format,
            decoder,
            source: path.to_path_buf(),
            track_id,
            sample_rate,
            channels,
            total_samples,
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
                Ok(Some(packet)) => {
                    if packet.track_id != self.track_id {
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

                    let mut samples = vec![0.0_f32; decoded.samples_interleaved()];
                    decoded.copy_to_slice_interleaved(&mut samples);
                    let mono = samples_to_mono(&samples, self.channels);

                    if mono.is_empty() {
                        continue;
                    }

                    return Ok(Some(mono));
                }
                Ok(None) => return Ok(None),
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

#[cfg(test)]
#[path = "../tests/unit/audio.rs"]
mod tests;
