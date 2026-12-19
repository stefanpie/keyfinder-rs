use std::f64::consts::PI;

use std::path::Path;
use std::sync::{Arc, Mutex};

use anyhow::{Result, anyhow, bail};
use once_cell::sync::Lazy;
use realfft::{RealFftPlanner, RealToComplex, num_complex::Complex};
use rustfft::FftPlanner;

use crate::audio::AudioStream;
use symphonia::core::audio::{
    Audio, AudioBuffer, GenericAudioBufferRef, conv::FromSample, sample::Sample,
};

const SEMITONES: usize = 12;
const OCTAVES: usize = 6;
const BANDS: usize = SEMITONES * OCTAVES;
const KEYS: usize = SEMITONES * 2;
const FFT_FRAME_SIZE: usize = 16384;
const HOP_SIZE: usize = FFT_FRAME_SIZE / 4;
const LPF_ORDER: usize = 160;
const FIR_CENTER: usize = LPF_ORDER / 2;
const TILE: usize = 256;
const LANES: usize = 16;
const PACKED_STRIDES: std::ops::RangeInclusive<usize> = 5..=11;
const ROW_LEN: usize = TILE + LPF_ORDER.div_ceil(*PACKED_STRIDES.start());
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
    /// Heuristic evidence score, not a calibrated probability.
    pub confidence: f64,
    pub similarity: f64,
    pub relative_margin: f64,
    pub tonal_strength: f64,
    pub consistency: f64,
    /// All 24 profiles in descending similarity order.
    pub scores: Vec<(Key, f64)>,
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

#[derive(Clone, Default)]
struct Channel {
    preprocessed_buffer: Vec<f64>,
    filter_buffer: Vec<f64>,
    phase: usize,
    offset: Option<f64>,
    dc: f64,
}

/// `a * b + c`, fused where the target has the instruction. Without it,
/// `mul_add` calls a slow library routine.
#[inline(always)]
fn multiply_add(a: f64, b: f64, c: f64) -> f64 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// Append one plane to each of `N` channels, subtracting each channel's first
/// sample. That keeps a constant offset from stepping against the filter's
/// zero padding. The DC blocker itself runs after decimation. Sets
/// `has_signal` if any channel differs from its first sample.
fn append_centred<const N: usize>(
    channels: &mut [Channel],
    planes: [impl Iterator<Item = f64>; N],
    has_signal: &mut bool,
) -> Result<()> {
    let channels: &mut [Channel; N] = channels.try_into()?;
    for (channel, plane) in channels.iter_mut().zip(planes) {
        let start = channel.filter_buffer.len();
        channel.filter_buffer.extend(plane);
        let tail = &mut channel.filter_buffer[start..];
        let Some(&first) = tail.first() else {
            continue;
        };
        if !tail.iter().fold(true, |ok, x| ok & x.is_finite()) {
            bail!("non-finite audio sample");
        }
        let offset = *channel.offset.get_or_insert(first);
        let mut signal = *has_signal;
        for x in tail {
            *x -= offset;
            signal |= *x != 0.0;
        }
        *has_signal = signal;
    }
    Ok(())
}

/// A 5 Hz DC blocker, `ac = x - dc; dc += alpha * ac`, computed four samples
/// at a time. `dc[n+k]` is `beta^k dc[n]` plus a weighted sum of earlier
/// inputs, so four outputs and the next state all come from one state.
struct DcBlocker {
    alpha: f64,
    power: [f64; 5],
    columns: [[f64; 4]; 4],
    last: [f64; 4],
}

impl DcBlocker {
    fn new(rate: f64) -> Self {
        let alpha = 1.0 - (-2.0 * PI * 5.0 / rate).exp();
        let power: [f64; 5] = std::array::from_fn(|k| (1.0 - alpha).powi(k as i32));
        Self {
            alpha,
            power,
            columns: std::array::from_fn(|j| {
                std::array::from_fn(|k| if j < k { alpha * power[k - 1 - j] } else { 0.0 })
            }),
            last: std::array::from_fn(|j| alpha * power[3 - j]),
        }
    }

    fn apply(&self, samples: &mut [f64], state: &mut f64) {
        let mut dc = *state;
        let (blocks, tail) = samples.as_chunks_mut::<4>();
        for x in blocks {
            let mut low: [f64; 4] = std::array::from_fn(|k| self.power[k] * dc);
            let mut next = self.power[4] * dc;
            for j in 0..4 {
                for k in 0..4 {
                    low[k] = multiply_add(self.columns[j][k], x[j], low[k]);
                }
                next = multiply_add(self.last[j], x[j], next);
            }
            for k in 0..4 {
                x[k] -= low[k];
            }
            dc = next;
        }
        for x in tail {
            *x -= dc;
            dc = multiply_add(*x, self.alpha, dc);
        }
        *state = dc;
    }
}

struct Workspace {
    channels: Vec<Channel>,
    has_signal: bool,
    spectral_energy: f64,
    tonal_energy: f64,
    chromagram: Vec<Vec<f64>>,
    plan: Arc<AnalysisPlan>,
    packed: Vec<f64>,
    spectrum: Vec<Complex<f64>>,
    scratch: Vec<Complex<f64>>,
    magnitudes: Vec<f64>,
    frame: Vec<f64>,
}

// Share immutable filter coefficients and kernels across files. Keep the
// cache bounded even when streams report unusual sample rates.
struct AnalysisPlan {
    sample_rate: u32,
    downsample_factor: usize,
    dc_blocker: DcBlocker,
    #[cfg(test)]
    lpf: LowPassFilter,
    pairs: [f64; FIR_CENTER],
    phase_pairs: Vec<(usize, usize, f64)>,
    phase_center: usize,
    center_tap: f64,
    chroma_transform: ChromaTransform,
}

static FFT: Lazy<Arc<dyn RealToComplex<f64>>> =
    Lazy::new(|| RealFftPlanner::new().plan_fft_forward(FFT_FRAME_SIZE));
static CLASSIFIER: Lazy<KeyClassifier> = Lazy::new(KeyClassifier::new);

impl AnalysisPlan {
    fn for_rate(sample_rate: u32) -> Result<Arc<Self>> {
        static PLANS: Mutex<Vec<Arc<AnalysisPlan>>> = Mutex::new(Vec::new());
        let mut plans = PLANS.lock().unwrap_or_else(|err| err.into_inner());
        if let Some(plan) = plans.iter().find(|p| p.sample_rate == sample_rate) {
            return Ok(Arc::clone(plan));
        }
        let lpf_cutoff = get_last_frequency() * 1.012;
        let ds_cutoff = get_last_frequency() * 1.10;
        let mut downsample_factor = (sample_rate as f64 / 2.0 / ds_cutoff).floor() as usize;
        if downsample_factor < 1 {
            downsample_factor = 1;
        }
        let downsampled_rate = (sample_rate / downsample_factor as u32).max(1);

        let lpf = LowPassFilter::new(LPF_ORDER, sample_rate, lpf_cutoff, LPF_FFT_SIZE)?;
        let chroma_transform = ChromaTransform::new(downsampled_rate)?;

        // The inverse FFT can leave mirrored taps a few ulps apart.
        // Average each pair once so the effective impulse response is symmetric.
        let pairs = std::array::from_fn(|i| {
            (lpf.coefficients[i] + lpf.coefficients[LPF_ORDER - i]) * 0.5 / lpf.gain
        });
        let offset = |i: usize| (i % downsample_factor) * ROW_LEN + i / downsample_factor;
        let phase_pairs = if PACKED_STRIDES.contains(&downsample_factor) {
            pairs
                .iter()
                .enumerate()
                .map(|(i, &tap)| (offset(i), offset(LPF_ORDER - i), tap))
                .collect()
        } else {
            Vec::new()
        };
        let plan = Arc::new(Self {
            sample_rate,
            downsample_factor,
            dc_blocker: DcBlocker::new(sample_rate as f64 / downsample_factor as f64),
            pairs,
            phase_pairs,
            phase_center: offset(FIR_CENTER),
            center_tap: lpf.coefficients[FIR_CENTER] / lpf.gain,
            #[cfg(test)]
            lpf,
            chroma_transform,
        });
        if plans.len() >= 8 {
            plans.remove(0);
        }
        plans.push(Arc::clone(&plan));
        Ok(plan)
    }
}

impl Workspace {
    // Preserve Symphonia's original f32 rounding before widening to f64.
    fn append_planes<S: Sample>(&mut self, buffer: &AudioBuffer<S>) -> Result<()>
    where
        f32: FromSample<S>,
    {
        let widen = |&s: &S| f64::from(f32::from_sample(s));
        let signal = &mut self.has_signal;
        let channels = &mut self.channels;
        let planes = buffer.num_planes();
        if channels.len() == 2 {
            let (left, right) = buffer.plane_pair(0, 1).unwrap();
            let both = [left, right].map(|plane| plane.iter().map(widen));
            append_centred(channels, both, signal)
        } else if planes == 2 {
            let (left, right) = buffer.plane_pair(0, 1).unwrap();
            let mono = left
                .iter()
                .zip(right)
                .map(|(l, r)| (widen(l) + widen(r)) * 0.5);
            append_centred(channels, [mono], signal)
        } else if planes > 2 {
            // Match the interleaved downmix's channel order and f64 summation.
            let mono = (0..buffer.frames()).map(|i| {
                let sum: f64 = buffer.iter_planes().map(|plane| widen(&plane[i])).sum();
                sum / planes as f64
            });
            append_centred(channels, [mono], signal)
        } else {
            let plane = buffer.iter_planes().next().unwrap();
            append_centred(channels, [plane.iter().map(widen)], signal)
        }
    }

    fn append_decoded(&mut self, decoded: GenericAudioBufferRef<'_>) -> Result<()> {
        use GenericAudioBufferRef::*;
        match decoded {
            F32(b) => self.append_planes(b),
            S32(b) => self.append_planes(b),
            S16(b) => self.append_planes(b),
            S24(b) => self.append_planes(b),
            U8(b) => self.append_planes(b),
            S8(b) => self.append_planes(b),
            U16(b) => self.append_planes(b),
            U24(b) => self.append_planes(b),
            U32(b) => self.append_planes(b),
            F64(b) => self.append_planes(b),
        }
    }

    fn new(sample_rate: u32) -> Result<Self> {
        let plan = AnalysisPlan::for_rate(sample_rate)?;
        let spectrum = FFT.make_output_vec();
        let scratch = FFT.make_scratch_vec();
        let magnitudes = vec![0.0; spectrum.len()];

        Ok(Self {
            channels: vec![Channel {
                filter_buffer: vec![0.0; LPF_ORDER / 2],
                ..Default::default()
            }],
            has_signal: false,
            spectral_energy: 0.0,
            tonal_energy: 0.0,
            chromagram: Vec::new(),
            packed: Vec::new(),
            plan,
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
    pipeline: bool,
    stereo: bool,
    window: Vec<f64>,
}

impl Default for KeyFinder {
    fn default() -> Self {
        Self::new()
    }
}

impl Channel {
    // Group input by phase so 16 adjacent output centres use contiguous reads.
    // Both layouts accumulate the same mirrored pairs, then the centre tap.
    fn packed_fir(&mut self, plan: &AnalysisPlan, ready: usize, scratch: &mut Vec<f64>) {
        let stride = plan.downsample_factor;
        scratch.resize(stride * ROW_LEN, 0.0);
        while self.phase < ready {
            let count = (ready - self.phase).div_ceil(stride).min(TILE);
            let input = &self.filter_buffer[self.phase..][..(count - 1) * stride + LPF_ORDER + 1];
            for (phase, row) in scratch.as_chunks_mut::<ROW_LEN>().0.iter_mut().enumerate() {
                for (x, &v) in row.iter_mut().zip(input.iter().skip(phase).step_by(stride)) {
                    *x = v;
                }
            }
            for base in (0..count).step_by(LANES) {
                let mut sums = [0.0; LANES];
                for &(left, right, tap) in &plan.phase_pairs {
                    let a = &scratch[base + left..][..LANES];
                    let b = &scratch[base + right..][..LANES];
                    for lane in 0..LANES {
                        sums[lane] = multiply_add(a[lane] + b[lane], tap, sums[lane]);
                    }
                }
                let center = &scratch[base + plan.phase_center..][..LANES];
                for lane in 0..LANES {
                    sums[lane] = multiply_add(center[lane], plan.center_tap, sums[lane]);
                }
                // Ignore padding in the final partial group.
                self.preprocessed_buffer
                    .extend_from_slice(&sums[..LANES.min(count - base)]);
            }
            self.phase += count * stride;
        }
    }
}

impl KeyFinder {
    pub fn new() -> Self {
        Self {
            pipeline: false,
            stereo: true,
            window: blackman_window(FFT_FRAME_SIZE),
        }
    }

    /// Preserve both channels of stereo files until after the FFT (default).
    /// Mono and surround files retain their existing treatment.
    pub fn with_stereo(mut self, enabled: bool) -> Self {
        self.stereo = enabled;
        self
    }

    /// Overlap file decoding with DSP using one additional thread per stream.
    pub fn with_pipeline(mut self, enabled: bool) -> Self {
        self.pipeline = enabled;
        self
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
        for chunk in samples.chunks(MIXXX_ANALYSIS_FRAMES_PER_CHUNK) {
            self.progressive_chromagram(&mut workspace, chunk, false)?;
        }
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
        let stereo = self.stereo && stream.channels() == 2;
        if stereo {
            workspace.channels.resize(2, workspace.channels[0].clone());
        }
        let channels = stream.channels();
        let mut report = |frames: usize| {
            processed_samples += frames as u64;
            notify_progress(
                &mut progress,
                ProgressUpdate {
                    processed_samples,
                    total_samples,
                },
            );
        };
        let mut block = Vec::new();
        let mix_channels = if stereo { 1 } else { channels };
        if self.pipeline {
            stream.process_pipelined(|packet| {
                crate::audio::convert_samples(packet, mix_channels, &mut block);
                self.progressive_chromagram(&mut workspace, &block, false)?;
                report(block.len() / workspace.channels.len());
                Ok(())
            })?;
        } else {
            let mut packet = Vec::new();
            while let Some(frames) = stream.with_decoded_block(|decoded| {
                if decoded.num_planes() == channels {
                    let frames = decoded.frames();
                    workspace.append_decoded(decoded)?;
                    self.filter_and_analyse(&mut workspace, false)?;
                    Ok(frames)
                } else {
                    // Preserve frame grouping if the decoder changes the channel count.
                    packet.resize(decoded.samples_interleaved(), 0.0);
                    decoded.copy_to_slice_interleaved(packet.as_mut_slice());
                    crate::audio::convert_samples(&packet, mix_channels, &mut block);
                    self.progressive_chromagram(&mut workspace, &block, false)?;
                    Ok(block.len() / workspace.channels.len())
                }
            })? {
                report(frames);
            }
        }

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

    fn detection_from_workspace(&self, workspace: &Workspace) -> Result<KeyDetection> {
        if workspace.chromagram.is_empty() {
            bail!("chromagram extraction produced zero hops");
        }

        let chroma_vector = collapse_chromagram(&workspace.chromagram);
        let classifier = &*CLASSIFIER;
        let scores = classifier.rank(&chroma_vector)?;
        let (top_key, top_similarity) = scores[0];
        let second = scores[1];
        let relative_pair = are_relative_keys(top_key, second.0);
        // Relative major/minor keys describe the same pitch-class collection.
        // Treat a close score between them as agreement, while keeping the
        // higher-scoring mode as the output label.
        let (winner, similarity, runner_up) = if relative_pair {
            (top_key, top_similarity, scores[2].1)
        } else {
            (top_key, top_similarity, second.1)
        };
        let relative_margin = (similarity - runner_up) / similarity.max(f64::EPSILON);
        let tonal_strength =
            workspace.tonal_energy / workspace.spectral_energy.max(f64::MIN_POSITIVE);
        let consistency = classifier.consistency(&workspace.chromagram, winner)?;
        let (key, confidence) = if !workspace.has_signal {
            (Key::Silence, 0.0)
        } else {
            let evidence = (relative_margin * tonal_strength * consistency).cbrt();
            (winner, similarity * evidence)
        };

        Ok(KeyDetection {
            key,
            confidence,
            similarity,
            relative_margin,
            tonal_strength,
            consistency,
            scores,
            chroma: chroma_vector,
        })
    }

    fn progressive_chromagram(
        &self,
        workspace: &mut Workspace,
        chunk: &[f64],
        flush_remainder: bool,
    ) -> Result<()> {
        // A 5 Hz DC blocker initialized to the first sample avoids a startup
        // impulse on constant input. State persists across decoder packets.
        let count = workspace.channels.len();
        if !chunk.len().is_multiple_of(count) {
            bail!("incomplete audio frame");
        }
        let signal = &mut workspace.has_signal;
        let channels = &mut workspace.channels;
        if count == 2 {
            let both = [0, 1].map(|i| chunk.iter().skip(i).step_by(2).copied());
            append_centred(channels, both, signal)?;
        } else {
            append_centred(channels, [chunk.iter().copied()], signal)?;
        }
        self.filter_and_analyse(workspace, flush_remainder)
    }

    fn filter_and_analyse(&self, workspace: &mut Workspace, flush_remainder: bool) -> Result<()> {
        for channel in &mut workspace.channels {
            if flush_remainder {
                channel.filter_buffer.extend([0.0; LPF_ORDER / 2]);
            }

            // Only emit centres with full look-ahead. Preserve both the overlap
            // and the distance to the next decimated centre across calls.
            let ready = channel.filter_buffer.len().saturating_sub(LPF_ORDER);
            // Packing pays off for at least four groups at common audio rates.
            let stride = workspace.plan.downsample_factor;
            let decimated = channel.preprocessed_buffer.len();
            if PACKED_STRIDES.contains(&stride) && ready > channel.phase + (4 * LANES - 1) * stride
            {
                channel.packed_fir(&workspace.plan, ready, &mut workspace.packed);
            }
            while channel.phase + 7 * stride < ready {
                let input = &channel.filter_buffer[channel.phase..];
                let windows: [&[f64]; 8] =
                    std::array::from_fn(|lane| &input[lane * stride..][..=LPF_ORDER]);
                let mut sums = [0.0; 8];
                for (i, &tap) in workspace.plan.pairs.iter().enumerate() {
                    for lane in 0..8 {
                        let pair = windows[lane][i] + windows[lane][LPF_ORDER - i];
                        sums[lane] = multiply_add(pair, tap, sums[lane]);
                    }
                }
                for lane in 0..8 {
                    let center = windows[lane][FIR_CENTER];
                    sums[lane] = multiply_add(center, workspace.plan.center_tap, sums[lane]);
                }
                channel.preprocessed_buffer.extend_from_slice(&sums);
                channel.phase += 8 * stride;
            }
            while channel.phase < ready {
                let window = &channel.filter_buffer[channel.phase..][..=LPF_ORDER];
                let mut sum = 0.0;
                for (i, &tap) in workspace.plan.pairs.iter().enumerate() {
                    sum = multiply_add(window[i] + window[LPF_ORDER - i], tap, sum);
                }
                sum = multiply_add(window[FIR_CENTER], workspace.plan.center_tap, sum);
                channel.preprocessed_buffer.push(sum);
                channel.phase += workspace.plan.downsample_factor;
            }
            let blocker = &workspace.plan.dc_blocker;
            blocker.apply(
                &mut channel.preprocessed_buffer[decimated..],
                &mut channel.dc,
            );
            channel.phase -= ready;
            channel.filter_buffer.drain(..ready);
        }
        self.chromagram_of_buffered_audio(workspace)
    }

    fn final_chromagram(&self, workspace: &mut Workspace) -> Result<()> {
        self.progressive_chromagram(workspace, &[], true)?;
        if workspace.channels[0].preprocessed_buffer.is_empty() {
            bail!("no audio samples available after preprocessing");
        }

        let sample_count = workspace.channels[0].preprocessed_buffer.len();
        let padded_hop_count = sample_count.div_ceil(HOP_SIZE).max(1);
        let final_sample_length = FFT_FRAME_SIZE + (padded_hop_count - 1) * HOP_SIZE;
        for channel in &mut workspace.channels {
            channel.preprocessed_buffer.resize(final_sample_length, 0.0);
        }

        self.chromagram_of_buffered_audio(workspace)
    }

    fn chromagram_of_buffered_audio(&self, workspace: &mut Workspace) -> Result<()> {
        let available = workspace.channels[0].preprocessed_buffer.len();
        if available < FFT_FRAME_SIZE {
            return Ok(());
        }

        let hops = 1 + (available - FFT_FRAME_SIZE) / HOP_SIZE;
        for hop in 0..hops {
            // Average magnitudes, so phase cancellation cannot erase a note.
            for (index, channel) in workspace.channels.iter().enumerate() {
                let input = &channel.preprocessed_buffer[hop * HOP_SIZE..][..FFT_FRAME_SIZE];
                for ((out, &sample), &weight) in
                    workspace.frame.iter_mut().zip(input).zip(&self.window)
                {
                    *out = sample * weight;
                }
                FFT.process_with_scratch(
                    &mut workspace.frame,
                    &mut workspace.spectrum,
                    &mut workspace.scratch,
                )
                .map_err(|err| anyhow!("FFT execution failed: {err}"))?;

                accumulate_magnitudes(
                    &mut workspace.magnitudes,
                    &workspace.spectrum,
                    index,
                    workspace.channels.len(),
                );
            }

            let chroma_vec = workspace
                .plan
                .chroma_transform
                .chroma_vector(&workspace.magnitudes);
            // Weight by frame energy so padded tails and silence don't vote
            // as strongly as the musical content.
            let offsets = &workspace.plan.chroma_transform.band_offsets;
            let start = offsets[0];
            let end = offsets[BANDS - 1] + 1;
            let spectrum = &workspace.magnitudes[start..end];
            let SpectralStats {
                energy,
                total,
                peak,
                log_sum,
            } = spectral_stats(&workspace.magnitudes, start, end);
            if energy > 0.0 {
                let mean = energy / spectrum.len() as f64;
                let geometric = (log_sum / spectrum.len() as f64).exp();
                // White noise has expected power flatness near 0.56.
                let peakedness = (1.0 - geometric / mean / 0.56).clamp(0.0, 1.0);
                // A single sinusoid spreads over several Blackman bins.
                // Measure its main lobe in power before chroma weighting.
                let dominant = spectrum[peak.saturating_sub(3)..(peak + 4).min(spectrum.len())]
                    .iter()
                    .map(|x| x * x)
                    .sum::<f64>()
                    / energy;
                let diversity = (2.0 * (1.0 - dominant)).clamp(0.0, 1.0);
                workspace.tonal_energy += energy * peakedness * diversity;
                workspace.spectral_energy += total;
            }
            workspace.chromagram.push(chroma_vec);
        }

        let discard = hops * HOP_SIZE;
        for channel in &mut workspace.channels {
            channel.preprocessed_buffer.drain(..discard);
        }
        Ok(())
    }
}

fn are_relative_keys(a: Key, b: Key) -> bool {
    fn pitch_class(key: Key) -> Option<(usize, bool)> {
        use Key::*;
        Some(match key {
            AMajor => (9, false),
            AMinor => (9, true),
            BbMajor => (10, false),
            BbMinor => (10, true),
            BMajor => (11, false),
            BMinor => (11, true),
            CMajor => (0, false),
            CMinor => (0, true),
            DbMajor => (1, false),
            DbMinor => (1, true),
            DMajor => (2, false),
            DMinor => (2, true),
            EbMajor => (3, false),
            EbMinor => (3, true),
            EMajor => (4, false),
            EMinor => (4, true),
            FMajor => (5, false),
            FMinor => (5, true),
            GbMajor => (6, false),
            GbMinor => (6, true),
            GMajor => (7, false),
            GMinor => (7, true),
            AbMajor => (8, false),
            AbMinor => (8, true),
            Silence => return None,
        })
    }
    match (pitch_class(a), pitch_class(b)) {
        (Some((x, major)), Some((y, other_major))) if major != other_major => {
            if major {
                (x + 9) % 12 == y
            } else {
                (y + 9) % 12 == x
            }
        }
        _ => false,
    }
}

// The first FFT overwrites the previous hop. Keep the stereo scaling
// before addition to match the original rounding, even for tiny inputs.
fn accumulate_magnitudes(
    output: &mut [f64],
    spectrum: &[Complex<f64>],
    channel: usize,
    channels: usize,
) {
    let bins = output.iter_mut().zip(spectrum);
    let magnitude = |x: &Complex<f64>| (x.re * x.re + x.im * x.im).sqrt();
    match (channel, channels) {
        (0, 1) => bins.for_each(|(out, x)| *out = magnitude(x)),
        (0, 2) => bins.for_each(|(out, x)| *out = magnitude(x) * 0.5),
        (1, 2) => bins.for_each(|(out, x)| *out += magnitude(x) * 0.5),
        _ => unreachable!("analysis uses one or two channels"),
    }
}

#[derive(Default)]
struct SpectralStats {
    energy: f64,
    total: f64,
    peak: usize,
    log_sum: f64,
}

// Accumulate power, log power and the peak in one pass over the analysis
// band. Keep each sum in bin order and choose the last maximum on ties.
fn spectral_stats(magnitudes: &[f64], start: usize, end: usize) -> SpectralStats {
    let band = &magnitudes[start..end];
    // Silent and padded frames need no logarithms. As before, frames with
    // zero in-band energy contribute nothing to either energy accumulator.
    if band.iter().all(|&x| x == 0.0) {
        return SpectralStats::default();
    }
    let mut energy = 0.0;
    let mut maximum = 0.0_f64;
    let mut log_sum = 0.0;
    // A sum of logs is the log of a product. Multiply mantissas in [1, 2) and
    // add exponents separately, taking one logarithm per lane and block. A
    // block is short enough that the product cannot overflow.
    for block in band.chunks(LANES * 512) {
        let mut energies = [0.0; LANES];
        let mut maxima = [0.0_f64; LANES];
        let mut mantissas = [1.0; LANES];
        let mut exponents = [0_i64; LANES];
        let mut add = |lane: usize, magnitude: f64| {
            let power = magnitude * magnitude;
            energies[lane] += power;
            maxima[lane] = maxima[lane].max(magnitude);
            let bits = power.max(f64::MIN_POSITIVE).to_bits();
            exponents[lane] += (bits >> 52) as i64 - 1023;
            mantissas[lane] *= f64::from_bits(bits & ((1 << 52) - 1) | 1.0_f64.to_bits());
        };
        let (groups, tail) = block.as_chunks::<LANES>();
        for group in groups {
            for (lane, &magnitude) in group.iter().enumerate() {
                add(lane, magnitude);
            }
        }
        for (lane, &magnitude) in tail.iter().enumerate() {
            add(lane, magnitude);
        }
        for lane in 0..LANES {
            energy += energies[lane];
            maximum = maximum.max(maxima[lane]);
            log_sum += exponents[lane] as f64 * std::f64::consts::LN_2 + mantissas[lane].ln();
        }
    }
    // The last maximum wins ties.
    let peak = band.iter().rposition(|&x| x == maximum).unwrap_or(0);
    let outside = magnitudes[..start].iter().chain(&magnitudes[end..]);
    let total = energy + outside.map(|x| x * x).sum::<f64>();
    SpectralStats {
        energy,
        total,
        peak,
        log_sum,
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

#[cfg(test)]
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

    #[cfg(test)]
    fn apply(&self, samples: &[f64]) -> Vec<f64> {
        let mut output = vec![0.0_f64; samples.len()];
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
            *output_sample = sum / self.gain;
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
            let bins = magnitudes.get(offset..).unwrap_or_default();
            let length = kernel.len().min(bins.len());
            let (bins, bins_tail) = bins[..length].as_chunks::<8>();
            let (taps, taps_tail) = kernel[..length].as_chunks::<8>();
            let mut sums = [0.0; 8];
            for (x, k) in bins.iter().zip(taps) {
                for lane in 0..8 {
                    sums[lane] = multiply_add(x[lane], k[lane], sums[lane]);
                }
            }
            let mut sum: f64 = sums.iter().sum();
            for (&x, &k) in bins_tail.iter().zip(taps_tail) {
                sum = multiply_add(x, k, sum);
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

        for (octave, tonic) in self.tonics.iter().enumerate() {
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
}

impl KeyClassifier {
    fn new() -> Self {
        let major =
            ToneProfile::new(&TONE_PROFILE_MAJOR).expect("major tone profile must be valid");
        let minor =
            ToneProfile::new(&TONE_PROFILE_MINOR).expect("minor tone profile must be valid");
        Self { major, minor }
    }

    // Eight hops span roughly 4–8 seconds at supported analysis rates.
    fn consistency(&self, hops: &[Vec<f64>], winner: Key) -> Result<f64> {
        let mut total = 0.0;
        let mut agreement = 0.0;
        for group in hops.chunks(8) {
            let local = collapse_chromagram(group);
            let weight = local.iter().sum::<f64>() * group.len() as f64;
            total += weight;
            if self.rank(&local)?[0].0 == winner {
                agreement += weight;
            }
        }
        Ok(agreement / total.max(f64::MIN_POSITIVE))
    }

    fn rank(&self, chroma: &[f64]) -> Result<Vec<(Key, f64)>> {
        let mut scores = [0.0_f64; KEYS];
        for i in 0..SEMITONES {
            scores[i * 2] = self.major.cosine_similarity(chroma, i)?;
            scores[i * 2 + 1] = self.minor.cosine_similarity(chroma, i)?;
        }
        let mut ranked: Vec<_> = scores
            .into_iter()
            .enumerate()
            .map(|(i, score)| (Key::from_index(i), score.clamp(0.0, 1.0)))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        Ok(ranked)
    }
}

#[cfg(test)]
#[path = "../tests/unit/keyfinder_dsp.rs"]
mod tests;
