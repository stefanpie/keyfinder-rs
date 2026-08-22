use std::f64::consts::PI;

use std::collections::VecDeque;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Result, anyhow, bail};
use once_cell::sync::Lazy;
use realfft::{RealFftPlanner, RealToComplex, num_complex::Complex};
use rustfft::FftPlanner;

use crate::audio::AudioStream;

const SEMITONES: usize = 12;
const OCTAVES: usize = 6;
const BANDS: usize = SEMITONES * OCTAVES;
const KEYS: usize = SEMITONES * 2;
const FFT_FRAME_SIZE: usize = 16384;
const HOP_SIZE: usize = FFT_FRAME_SIZE / 4;
const LPF_ORDER: usize = 160;
const LPF_FFT_SIZE: usize = 2048;
const DIRECT_SK_STRETCH: f64 = 0.8;
/// Mixxx feeds libkeyfinder 4096 decoded audio frames per analyzer call.
const MIXXX_ANALYSIS_FRAMES_PER_CHUNK: usize = 4096;

const FREQUENCIES: [f64; BANDS] = [
    32.7031956625748,
    34.647828872109,
    36.708095989676,
    38.8908729652601,
    41.2034446141088,
    43.6535289291255,
    46.2493028389543,
    48.9994294977187,
    51.9130871974932,
    55.0,
    58.2704701897613,
    61.7354126570155,
    65.4063913251497,
    69.2956577442181,
    73.4161919793519,
    77.7817459305203,
    82.4068892282175,
    87.307057858251,
    92.4986056779087,
    97.9988589954374,
    103.826174394986,
    110.0,
    116.540940379523,
    123.470825314031,
    130.812782650299,
    138.591315488436,
    146.832383958704,
    155.563491861041,
    164.813778456435,
    174.614115716502,
    184.997211355817,
    195.997717990875,
    207.652348789973,
    220.0,
    233.081880759045,
    246.941650628062,
    261.625565300599,
    277.182630976872,
    293.664767917408,
    311.126983722081,
    329.62755691287,
    349.228231433004,
    369.994422711635,
    391.99543598175,
    415.304697579946,
    440.000000000001,
    466.163761518091,
    493.883301256125,
    523.251130601198,
    554.365261953745,
    587.329535834816,
    622.253967444163,
    659.255113825741,
    698.456462866009,
    739.98884542327,
    783.9908719635,
    830.609395159892,
    880.000000000002,
    932.327523036182,
    987.76660251225,
    1046.5022612024,
    1108.73052390749,
    1174.65907166963,
    1244.50793488833,
    1318.51022765148,
    1396.91292573202,
    1479.97769084654,
    1567.981743927,
    1661.21879031978,
    1760.0,
    1864.65504607236,
    1975.5332050245,
];

const MAJOR_PROFILE: [f64; SEMITONES] = [
    7.239_005_026_181_452,
    3.503_511_667_251_587,
    3.584_451_775_366_494,
    2.845_118_164_786_763,
    5.818_988_921_185_499,
    4.558_650_574_153_21,
    2.447_788_505_455_065_4,
    6.994_731_921_468_295,
    3.391_066_136_735_048_5,
    4.556_142_566_551_435,
    4.073_926_666_635_236,
    4.459_327_573_788_869,
];

const MINOR_PROFILE: [f64; SEMITONES] = [
    7.002_550_450_602_844,
    3.143_602_790_159_967,
    4.359_043_197_149_625,
    5.404_181_207_189_341,
    3.672_344_208_793_061_3,
    4.089_711_849_177_979,
    3.907_914_359_915_54,
    6.199_602_885_623_165,
    3.634_246_256_252_774,
    2.872_411_910_798_755_6,
    5.354_679_997_945_427,
    3.832_420_385_950_483_5,
];

const OCTAVE_WEIGHTS: [f64; OCTAVES] = [
    0.399_972_675_5,
    0.556_344_252_483_006_5,
    0.524_966_363_451_435_4,
    0.608_475_483_842_777_3,
    0.598_981_156_8,
    0.490_724_353_179_609_94,
];

static TONE_PROFILE_MAJOR: Lazy<Vec<f64>> = Lazy::new(|| build_tone_profile(&MAJOR_PROFILE));
static TONE_PROFILE_MINOR: Lazy<Vec<f64>> = Lazy::new(|| build_tone_profile(&MINOR_PROFILE));

/// Result of a single key detection run.
#[derive(Debug, Clone)]
pub struct KeyDetection {
    pub key: Key,
    pub confidence: f64,
    pub chroma: Vec<f64>,
}

#[derive(Debug, Clone, Copy)]
pub struct ProgressUpdate {
    pub processed_samples: u64,
    pub total_samples: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyMode {
    Major,
    Minor,
    Silence,
}

impl KeyMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            KeyMode::Major => "major",
            KeyMode::Minor => "minor",
            KeyMode::Silence => "silence",
        }
    }
}

struct Workspace {
    preprocessed_buffer: VecDeque<f64>,
    remainder_buffer: Vec<f64>,
    chromagram: Vec<Vec<f64>>,
    downsample_factor: usize,
    lpf: LowPassFilter,
    chroma_transform: ChromaTransform,
    fft: Arc<dyn RealToComplex<f64>>,
    spectrum: Vec<Complex<f64>>,
    scratch: Vec<Complex<f64>>,
    magnitudes: Vec<f64>,
    frame: Vec<f64>,
}

impl Workspace {
    fn new(sample_rate: u32) -> Result<Self> {
        let lpf_cutoff = get_last_frequency() * 1.012;
        let ds_cutoff = get_last_frequency() * 1.10;
        let mut downsample_factor = (sample_rate as f64 / 2.0 / ds_cutoff).floor() as usize;
        if downsample_factor < 1 {
            downsample_factor = 1;
        }
        let downsampled_rate = (sample_rate / downsample_factor as u32).max(1);

        let lpf = LowPassFilter::new(LPF_ORDER, sample_rate, lpf_cutoff, LPF_FFT_SIZE)?;
        let chroma_transform = ChromaTransform::new(downsampled_rate)?;

        let mut planner = RealFftPlanner::<f64>::new();
        let fft = planner.plan_fft_forward(FFT_FRAME_SIZE);
        let spectrum = fft.make_output_vec();
        let scratch = fft.make_scratch_vec();
        let magnitudes = vec![0.0; spectrum.len()];

        Ok(Self {
            preprocessed_buffer: VecDeque::new(),
            remainder_buffer: Vec::new(),
            chromagram: Vec::new(),
            downsample_factor,
            lpf,
            chroma_transform,
            fft,
            spectrum,
            scratch,
            magnitudes,
            frame: vec![0.0; FFT_FRAME_SIZE],
        })
    }
}

#[allow(clippy::upper_case_acronyms)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Key {
    AMajor,
    AMinor,
    BbMajor,
    BbMinor,
    BMajor,
    BMinor,
    CMajor,
    CMinor,
    DbMajor,
    DbMinor,
    DMajor,
    DMinor,
    EbMajor,
    EbMinor,
    EMajor,
    EMinor,
    FMajor,
    FMinor,
    GbMajor,
    GbMinor,
    GMajor,
    GMinor,
    AbMajor,
    AbMinor,
    Silence,
}

impl Key {
    fn from_index(index: usize) -> Self {
        const ORDER: [Key; KEYS] = [
            Key::AMajor,
            Key::AMinor,
            Key::BbMajor,
            Key::BbMinor,
            Key::BMajor,
            Key::BMinor,
            Key::CMajor,
            Key::CMinor,
            Key::DbMajor,
            Key::DbMinor,
            Key::DMajor,
            Key::DMinor,
            Key::EbMajor,
            Key::EbMinor,
            Key::EMajor,
            Key::EMinor,
            Key::FMajor,
            Key::FMinor,
            Key::GbMajor,
            Key::GbMinor,
            Key::GMajor,
            Key::GMinor,
            Key::AbMajor,
            Key::AbMinor,
        ];
        ORDER.get(index).copied().unwrap_or(Key::Silence)
    }

    pub fn label(&self) -> &'static str {
        match self {
            Key::AMajor | Key::AMinor => "A",
            Key::BbMajor | Key::BbMinor => "Bb",
            Key::BMajor | Key::BMinor => "B",
            Key::CMajor | Key::CMinor => "C",
            Key::DbMajor | Key::DbMinor => "Db",
            Key::DMajor | Key::DMinor => "D",
            Key::EbMajor | Key::EbMinor => "Eb",
            Key::EMajor | Key::EMinor => "E",
            Key::FMajor | Key::FMinor => "F",
            Key::GbMajor | Key::GbMinor => "Gb",
            Key::GMajor | Key::GMinor => "G",
            Key::AbMajor | Key::AbMinor => "Ab",
            Key::Silence => "Silence",
        }
    }

    pub fn mode(&self) -> KeyMode {
        match self {
            Key::AMajor
            | Key::BbMajor
            | Key::BMajor
            | Key::CMajor
            | Key::DbMajor
            | Key::DMajor
            | Key::EbMajor
            | Key::EMajor
            | Key::FMajor
            | Key::GbMajor
            | Key::GMajor
            | Key::AbMajor => KeyMode::Major,
            Key::AMinor
            | Key::BbMinor
            | Key::BMinor
            | Key::CMinor
            | Key::DbMinor
            | Key::DMinor
            | Key::EbMinor
            | Key::EMinor
            | Key::FMinor
            | Key::GbMinor
            | Key::GMinor
            | Key::AbMinor => KeyMode::Minor,
            Key::Silence => KeyMode::Silence,
        }
    }

    pub fn tag(&self) -> String {
        match self.mode() {
            KeyMode::Major => self.label().to_string(),
            KeyMode::Minor => format!("{}m", self.label()),
            KeyMode::Silence => self.label().to_string(),
        }
    }
}

pub struct KeyFinder {
    window: Vec<f64>,
}

impl Default for KeyFinder {
    fn default() -> Self {
        Self::new()
    }
}

impl KeyFinder {
    pub fn new() -> Self {
        Self {
            window: blackman_window(FFT_FRAME_SIZE),
        }
    }

    /// Detect the musical key from an audio file path.
    pub fn detect_file(&self, path: impl AsRef<Path>) -> Result<KeyDetection> {
        let mut stream = AudioStream::open(path)?;
        self.detect_stream_with_progress(&mut stream, None)
    }

    /// Detect the key by streaming from an `AudioStream`, mirroring libkeyfinder's progressive workflow.
    pub fn detect_stream(&self, stream: &mut AudioStream) -> Result<KeyDetection> {
        self.detect_stream_with_progress(stream, None)
    }

    /// Detect the musical key of monophonic samples already decoded into memory.
    ///
    /// Keeping decoding outside the detector makes DSP behavior deterministic and
    /// allows callers to test or reuse the analysis pipeline without an audio
    /// container. `samples` must be ordered in time and use `sample_rate` Hz.
    pub fn detect_samples(&self, samples: &[f64], sample_rate: u32) -> Result<KeyDetection> {
        let mut workspace = Workspace::new(sample_rate)?;
        let mut pending = Vec::new();
        self.consume_mixxx_sized_chunks(&mut workspace, &mut pending, samples)?;
        self.flush_analysis_chunk(&mut workspace, &mut pending)?;
        self.final_chromagram(&mut workspace)?;
        self.detection_from_workspace(&workspace)
    }

    /// Detect the key while allowing optional progress callbacks.
    pub fn detect_stream_with_progress(
        &self,
        stream: &mut AudioStream,
        mut progress: Option<&mut dyn FnMut(ProgressUpdate)>,
    ) -> Result<KeyDetection> {
        let mut workspace = Workspace::new(stream.sample_rate())?;
        let total_samples = stream.total_samples();
        let mut processed_samples = 0_u64;
        let mut pending = Vec::new();

        while let Some(block) = stream.next_mono_block()? {
            processed_samples += block.len() as u64;
            self.consume_mixxx_sized_chunks(&mut workspace, &mut pending, &block)?;
            notify_progress(
                &mut progress,
                ProgressUpdate {
                    processed_samples,
                    total_samples,
                },
            );
        }

        self.flush_analysis_chunk(&mut workspace, &mut pending)?;
        self.final_chromagram(&mut workspace)?;

        notify_progress(
            &mut progress,
            ProgressUpdate {
                processed_samples: total_samples.unwrap_or(processed_samples),
                total_samples,
            },
        );

        self.detection_from_workspace(&workspace)
    }

    fn consume_mixxx_sized_chunks(
        &self,
        workspace: &mut Workspace,
        pending: &mut Vec<f64>,
        samples: &[f64],
    ) -> Result<()> {
        pending.extend_from_slice(samples);
        let complete_samples =
            pending.len() / MIXXX_ANALYSIS_FRAMES_PER_CHUNK * MIXXX_ANALYSIS_FRAMES_PER_CHUNK;

        for chunk in pending[..complete_samples]
            .as_chunks::<MIXXX_ANALYSIS_FRAMES_PER_CHUNK>()
            .0
        {
            self.progressive_chromagram(workspace, chunk, false)?;
        }
        if complete_samples > 0 {
            pending.drain(..complete_samples);
        }
        Ok(())
    }

    fn flush_analysis_chunk(
        &self,
        workspace: &mut Workspace,
        pending: &mut Vec<f64>,
    ) -> Result<()> {
        if !pending.is_empty() {
            self.progressive_chromagram(workspace, pending, false)?;
            pending.clear();
        }
        Ok(())
    }

    fn detection_from_workspace(&self, workspace: &Workspace) -> Result<KeyDetection> {
        if workspace.chromagram.is_empty() {
            bail!("chromagram extraction produced zero hops");
        }

        let chroma_vector = collapse_chromagram(&workspace.chromagram);
        let classifier = KeyClassifier::new();
        let (key, confidence) = classifier.classify(&chroma_vector)?;

        Ok(KeyDetection {
            key,
            confidence,
            chroma: chroma_vector,
        })
    }

    fn progressive_chromagram(
        &self,
        workspace: &mut Workspace,
        chunk: &[f64],
        flush_remainder: bool,
    ) -> Result<()> {
        if chunk.is_empty() && workspace.remainder_buffer.is_empty() {
            return Ok(());
        }

        let mut working = Vec::with_capacity(workspace.remainder_buffer.len() + chunk.len());
        working.append(&mut workspace.remainder_buffer);
        working.extend_from_slice(chunk);

        let ds_factor = workspace.downsample_factor;
        if ds_factor == 0 {
            bail!("downsample factor must be > 0");
        }

        if !flush_remainder && !working.is_empty() {
            let buffer_excess = working.len() % ds_factor;
            if buffer_excess != 0 {
                workspace.remainder_buffer = working.split_off(working.len() - buffer_excess);
            }
        }

        if working.is_empty() {
            return Ok(());
        }

        let filtered = workspace.lpf.apply(&working);
        let downsampled = downsample(&filtered, ds_factor);
        for sample in downsampled {
            workspace.preprocessed_buffer.push_back(sample);
        }

        self.chromagram_of_buffered_audio(workspace)
    }

    fn final_chromagram(&self, workspace: &mut Workspace) -> Result<()> {
        self.progressive_chromagram(workspace, &[], true)?;
        if workspace.preprocessed_buffer.is_empty() {
            bail!("no audio samples available after preprocessing");
        }

        let sample_count = workspace.preprocessed_buffer.len();
        let padded_hop_count = sample_count.div_ceil(HOP_SIZE).max(1);
        let final_sample_length = FFT_FRAME_SIZE + (padded_hop_count - 1) * HOP_SIZE;
        if workspace.preprocessed_buffer.len() < final_sample_length {
            workspace
                .preprocessed_buffer
                .resize(final_sample_length, 0.0);
        }

        self.chromagram_of_buffered_audio(workspace)
    }

    fn chromagram_of_buffered_audio(&self, workspace: &mut Workspace) -> Result<()> {
        let available = workspace.preprocessed_buffer.len();
        if available < FFT_FRAME_SIZE {
            return Ok(());
        }

        let hops = 1 + (available - FFT_FRAME_SIZE) / HOP_SIZE;
        for hop in 0..hops {
            for sample in 0..FFT_FRAME_SIZE {
                let index = hop * HOP_SIZE + sample;
                workspace.frame[sample] = *workspace.preprocessed_buffer.get(index).unwrap_or(&0.0);
            }
            apply_window(&mut workspace.frame, &self.window);
            workspace
                .fft
                .process_with_scratch(
                    &mut workspace.frame,
                    &mut workspace.spectrum,
                    &mut workspace.scratch,
                )
                .map_err(|err| anyhow!("FFT execution failed: {err}"))?;

            for (i, complex) in workspace.spectrum.iter().enumerate() {
                workspace.magnitudes[i] =
                    (complex.re * complex.re + complex.im * complex.im).sqrt();
            }

            let chroma_vec = workspace
                .chroma_transform
                .chroma_vector(&workspace.magnitudes);
            workspace.chromagram.push(chroma_vec);
        }

        let discard = hops * HOP_SIZE;
        for _ in 0..discard {
            workspace.preprocessed_buffer.pop_front();
        }
        Ok(())
    }
}

fn notify_progress(progress: &mut Option<&mut dyn FnMut(ProgressUpdate)>, update: ProgressUpdate) {
    if let Some(callback) = progress.as_mut() {
        (**callback)(update);
    }
}

fn build_tone_profile(base: &[f64; SEMITONES]) -> Vec<f64> {
    let mut profile = Vec::with_capacity(BANDS);
    for octave_weight in OCTAVE_WEIGHTS {
        for &semitone_weight in base {
            profile.push(octave_weight * semitone_weight);
        }
    }
    profile
}

fn get_frequency_of_band(band: usize) -> f64 {
    FREQUENCIES[band]
}

fn get_last_frequency() -> f64 {
    FREQUENCIES[BANDS - 1]
}

fn downsample(samples: &[f64], factor: usize) -> Vec<f64> {
    if factor <= 1 {
        return samples.to_vec();
    }
    let mut output = Vec::with_capacity(samples.len().div_ceil(factor));
    let mut index = 0;
    while index < samples.len() {
        output.push(samples[index]);
        index += factor;
    }
    output
}

fn apply_window(frame: &mut [f64], window: &[f64]) {
    for (sample, win) in frame.iter_mut().zip(window.iter()) {
        *sample *= *win;
    }
}

fn blackman_window(size: usize) -> Vec<f64> {
    (0..size)
        .map(|n| {
            0.42 - 0.5 * (2.0 * PI * n as f64 / (size as f64 - 1.0)).cos()
                + 0.08 * (4.0 * PI * n as f64 / (size as f64 - 1.0)).cos()
        })
        .collect()
}

fn hamming_window(n: usize, len: usize) -> f64 {
    if len <= 1 {
        return 1.0;
    }
    0.54 - 0.46 * (2.0 * PI * n as f64 / (len as f64 - 1.0)).cos()
}

fn collapse_chromagram(chromagram: &[Vec<f64>]) -> Vec<f64> {
    let mut collapsed = vec![0.0_f64; BANDS];
    for hop in chromagram {
        for (i, value) in hop.iter().enumerate().take(BANDS) {
            collapsed[i] += *value;
        }
    }
    let hops = chromagram.len() as f64;
    if hops > 0.0 {
        for value in &mut collapsed {
            *value /= hops;
        }
    }
    collapsed
}

struct LowPassFilter {
    coefficients: Vec<f64>,
    gain: f64,
}

impl LowPassFilter {
    fn new(
        order: usize,
        frame_rate: u32,
        corner_frequency: f64,
        fft_frame_size: usize,
    ) -> Result<Self> {
        if !order.is_multiple_of(2) {
            bail!("low-pass filter order must be even");
        }
        if order > fft_frame_size / 4 {
            bail!("low-pass filter order must be <= FFT frame size / 4");
        }
        if frame_rate == 0 {
            bail!("frame rate must be positive");
        }

        let cutoff_point = corner_frequency / frame_rate as f64;
        if cutoff_point <= 0.0 || cutoff_point >= 0.5 {
            bail!("invalid cutoff point for FIR filter");
        }

        let tau = 0.5 / cutoff_point;
        let mut spectrum = vec![Complex { re: 0.0, im: 0.0 }; fft_frame_size];
        for i in 0..(fft_frame_size / 2) {
            let bin_freq = i as f64 / fft_frame_size as f64;
            let value = if bin_freq <= cutoff_point { tau } else { 0.0 };
            spectrum[i].re = value;
            if i > 0 {
                // FFTW's complex-to-real transform receives only the positive
                // half-spectrum and supplies this Hermitian mirror implicitly.
                // rustfft consumes the complete complex spectrum, so construct
                // the corresponding negative-frequency bin explicitly.
                spectrum[fft_frame_size - i].re = value;
            }
        }

        let mut planner = FftPlanner::<f64>::new();
        let fft = planner.plan_fft_inverse(fft_frame_size);
        fft.process(&mut spectrum);
        let scale = 1.0 / fft_frame_size as f64;
        let time_domain: Vec<f64> = spectrum.iter().map(|c| c.re * scale).collect();

        let impulse_length = order + 1;
        let centre = order / 2;
        let mut coefficients = Vec::with_capacity(impulse_length);
        let mut gain = 0.0;

        for i in 0..impulse_length {
            let index = (fft_frame_size + i - centre) % fft_frame_size;
            let coeff = time_domain[index] * hamming_window(i, impulse_length);
            coefficients.push(coeff);
            gain += coeff;
        }

        if gain == 0.0 {
            bail!("computed FIR filter with zero gain");
        }

        Ok(Self { coefficients, gain })
    }

    fn apply(&self, samples: &[f64]) -> Vec<f64> {
        let mut output = vec![0.0_f64; samples.len()];
        let norm = 1.0 / self.gain;
        let delay = self.coefficients.len() / 2;

        // Match libkeyfinder's centred FIR convolution. Each output sample is
        // aligned with the middle coefficient and therefore uses `delay`
        // samples of look-behind and look-ahead. Samples outside the block are
        // zero padded, just as in the reference implementation.
        for (output_index, output_sample) in output.iter_mut().enumerate() {
            let mut sum = 0.0;
            for (coefficient_index, coefficient) in self.coefficients.iter().enumerate() {
                let input_index =
                    output_index as isize + coefficient_index as isize - delay as isize;
                if let Some(sample) = usize::try_from(input_index)
                    .ok()
                    .and_then(|index| samples.get(index))
                {
                    sum += coefficient * sample;
                }
            }
            *output_sample = sum * norm;
        }
        output
    }
}

struct ChromaTransform {
    band_offsets: Vec<usize>,
    kernels: Vec<Vec<f64>>,
}

impl ChromaTransform {
    fn new(frame_rate: u32) -> Result<Self> {
        if frame_rate < 1 {
            bail!("frame rate must be positive");
        }
        if get_last_frequency() > frame_rate as f64 / 2.0 {
            bail!("analysis frequencies exceed Nyquist frequency");
        }
        if frame_rate as f64 / FFT_FRAME_SIZE as f64
            > (get_frequency_of_band(1) - get_frequency_of_band(0))
        {
            bail!("insufficient low-end spectral resolution");
        }

        let mut band_offsets = vec![0_usize; BANDS];
        let mut kernels = vec![Vec::new(); BANDS];

        let q_factor = DIRECT_SK_STRETCH * (2f64.powf(1.0 / SEMITONES as f64) - 1.0);

        for band in 0..BANDS {
            let centre_of_window =
                get_frequency_of_band(band) * FFT_FRAME_SIZE as f64 / frame_rate as f64;
            let width_of_window = centre_of_window * q_factor;
            let beginning_of_window = centre_of_window - width_of_window / 2.0;
            let end_of_window = beginning_of_window + width_of_window;

            let mut sum_of_coefficients = 0.0;
            let first_bin = beginning_of_window.ceil().max(0.0) as usize;
            let last_bin = end_of_window.floor() as usize;
            band_offsets[band] = first_bin;
            if last_bin < first_bin {
                continue;
            }
            let mut coefficients = Vec::new();
            for fft_bin in first_bin..=last_bin {
                if fft_bin >= (FFT_FRAME_SIZE / 2 + 1) {
                    break;
                }
                let coefficient =
                    kernel_window(fft_bin as f64 - beginning_of_window, width_of_window);
                sum_of_coefficients += coefficient;
                coefficients.push(coefficient);
            }

            if sum_of_coefficients == 0.0 {
                kernels[band] = Vec::new();
                continue;
            }

            for coeff in &mut coefficients {
                *coeff = *coeff / sum_of_coefficients * get_frequency_of_band(band);
            }

            kernels[band] = coefficients;
        }

        Ok(Self {
            band_offsets,
            kernels,
        })
    }

    fn chroma_vector(&self, magnitudes: &[f64]) -> Vec<f64> {
        let mut chroma = vec![0.0_f64; BANDS];
        for (band, chroma_band) in chroma.iter_mut().enumerate() {
            let offset = self.band_offsets[band];
            let kernel = &self.kernels[band];
            if kernel.is_empty() {
                continue;
            }
            let mut sum = 0.0;
            for (j, coefficient) in kernel.iter().enumerate() {
                let idx = offset + j;
                if idx >= magnitudes.len() {
                    break;
                }
                sum += magnitudes[idx] * coefficient;
            }
            *chroma_band = sum;
        }
        chroma
    }
}

fn kernel_window(n: f64, width: f64) -> f64 {
    1.0 - ((2.0 * PI * n) / width).cos()
}

struct ToneProfile {
    tonics: Vec<TonicRing>,
}

struct TonicRing {
    values: [f64; SEMITONES],
    base: usize,
}

impl ToneProfile {
    fn new(custom_profile: &[f64]) -> Result<Self> {
        if custom_profile.len() != BANDS {
            bail!("tone profile must contain {} elements", BANDS);
        }
        let mut tonics = Vec::with_capacity(OCTAVES);
        for octave in 0..OCTAVES {
            let mut ring = [0.0_f64; SEMITONES];
            for semitone in 0..SEMITONES {
                ring[semitone] = custom_profile[octave * SEMITONES + semitone];
            }
            tonics.push(TonicRing {
                values: ring,
                base: 3,
            });
        }
        Ok(Self { tonics })
    }

    fn cosine_similarity(&self, input: &[f64], offset: usize) -> Result<f64> {
        if input.len() != BANDS {
            bail!("chroma vector must have {} elements", BANDS);
        }
        let mut intersection = 0.0;
        let mut profile_norm = 0.0;
        let mut input_norm = 0.0;
        let rotation = offset % SEMITONES;

        for octave in 0..OCTAVES {
            let tonic = &self.tonics[octave];
            for semitone in 0..SEMITONES {
                let input_idx = octave * SEMITONES + semitone;
                let profile_idx = (tonic.base + semitone + SEMITONES - rotation) % SEMITONES;
                let profile_value = tonic.values[profile_idx];
                let input_value = input[input_idx];
                intersection += input_value * profile_value;
                profile_norm += profile_value * profile_value;
                input_norm += input_value * input_value;
            }
        }

        if profile_norm == 0.0 || input_norm == 0.0 {
            return Ok(0.0);
        }

        Ok(intersection / (profile_norm.sqrt() * input_norm.sqrt()))
    }
}

struct KeyClassifier {
    major: ToneProfile,
    minor: ToneProfile,
    silence: ToneProfile,
}

impl KeyClassifier {
    fn new() -> Self {
        let major =
            ToneProfile::new(&TONE_PROFILE_MAJOR).expect("major tone profile must be valid");
        let minor =
            ToneProfile::new(&TONE_PROFILE_MINOR).expect("minor tone profile must be valid");
        let silence =
            ToneProfile::new(&[0.0_f64; BANDS]).expect("silence tone profile must be valid");
        Self {
            major,
            minor,
            silence,
        }
    }

    fn classify(&self, chroma: &[f64]) -> Result<(Key, f64)> {
        let mut scores = [0.0_f64; KEYS];
        for i in 0..SEMITONES {
            scores[i * 2] = self.major.cosine_similarity(chroma, i)?;
            scores[i * 2 + 1] = self.minor.cosine_similarity(chroma, i)?;
        }
        let mut best_score = self.silence.cosine_similarity(chroma, 0)?;
        let mut best_key = Key::Silence;
        for (i, score) in scores.iter().enumerate() {
            if *score > best_score {
                best_score = *score;
                best_key = Key::from_index(i);
            }
        }
        Ok((best_key, best_score))
    }
}

#[cfg(test)]
#[path = "../tests/unit/keyfinder_dsp.rs"]
mod tests;
