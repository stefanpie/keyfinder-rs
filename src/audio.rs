use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow};
use symphonia::{
    core::{
        audio::GenericAudioBufferRef,
        codecs::audio::{AudioDecoder, AudioDecoderOptions},
        errors::Error as SymphoniaError,
        formats::probe::Hint,
        formats::{FormatOptions, FormatReader, TrackType},
        io::MediaSourceStream,
        meta::MetadataOptions,
    },
    default::{get_codecs, get_probe},
};

/// Streaming audio decoder that yields mono or interleaved sample blocks.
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
        Ok(self
            .next_interleaved_block()?
            .map(|samples| samples_to_mono(&samples, self.channels)))
    }

    /// Decode one packet, preserving channel order within each frame.
    pub fn next_interleaved_block(&mut self) -> Result<Option<Vec<f32>>> {
        self.with_decoded_block(|decoded| {
            let mut samples = vec![0.0; decoded.samples_interleaved()];
            decoded.copy_to_slice_interleaved(&mut samples);
            Ok(samples)
        })
    }

    /// Decode ahead on a scoped thread. Only owned samples cross the thread
    /// boundary, since Symphonia reuses its planes on every decoder call.
    pub(crate) fn process_pipelined(
        &mut self,
        mut consume: impl FnMut(&[f32]) -> Result<()>,
    ) -> Result<()> {
        use std::sync::mpsc::sync_channel;
        #[derive(Default)]
        struct Batch {
            samples: Vec<f32>,
            ends: Vec<usize>,
        }

        std::thread::scope(|scope| {
            let (ready, batches) = sync_channel(2);
            let (recycle, pool) = sync_channel::<Batch>(4);
            let decoder =
                std::thread::Builder::new().spawn_scoped(scope, move || -> Result<()> {
                    loop {
                        let mut batch = pool.try_recv().unwrap_or_default();
                        batch.samples.clear();
                        batch.ends.clear();
                        // Amortize thread handoff but preserve packet boundaries for
                        // progress callbacks and floating-point accumulation order.
                        let mut status = Ok(Some(()));
                        while batch.samples.len() < 16384 && batch.ends.len() < 32 {
                            status = self.with_decoded_block(|decoded| {
                                let start = batch.samples.len();
                                batch
                                    .samples
                                    .resize(start + decoded.samples_interleaved(), 0.0);
                                decoded.copy_to_slice_interleaved(&mut batch.samples[start..]);
                                batch.ends.push(batch.samples.len());
                                Ok(())
                            });
                            if !matches!(status, Ok(Some(()))) {
                                break;
                            }
                        }
                        if !batch.ends.is_empty() && ready.send(batch).is_err() {
                            return Ok(());
                        }
                        if status?.is_none() {
                            return Ok(());
                        }
                    }
                })?;

            // Moving the receiver into the loop unblocks any pending send on
            // early return, including errors from the analysis callback.
            for batch in batches {
                let mut start = 0;
                for &end in &batch.ends {
                    consume(&batch.samples[start..end])?;
                    start = end;
                }
                let _ = recycle.try_send(batch);
            }
            decoder
                .join()
                .map_err(|_| anyhow!("audio decoder thread panicked"))?
        })
    }

    /// Borrow the decoder's planes until the next packet, skipping empty blocks.
    pub(crate) fn with_decoded_block<T>(
        &mut self,
        consume: impl FnOnce(GenericAudioBufferRef<'_>) -> Result<T>,
    ) -> Result<Option<T>> {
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

                    if decoded.samples_interleaved() != 0 {
                        return consume(decoded).map(Some);
                    }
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
    let mut mono = Vec::new();
    convert_samples(samples, channels, &mut mono);
    mono
}

pub(crate) fn convert_samples(samples: &[f32], channels: usize, output: &mut Vec<f64>) {
    output.clear();
    match channels {
        0 | 1 => output.extend(samples.iter().copied().map(f64::from)),
        2 if samples.len().is_multiple_of(2) => {
            output.extend(
                samples
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| (f64::from(pair[0]) + f64::from(pair[1])) * 0.5),
            );
        }
        _ => output.extend(
            samples
                .chunks(channels)
                .map(|frame| frame.iter().map(|&x| f64::from(x)).sum::<f64>() / channels as f64),
        ),
    }
}

#[cfg(test)]
#[path = "../tests/unit/audio.rs"]
mod tests;
