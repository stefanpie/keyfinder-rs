use approx::assert_abs_diff_eq;

use super::*;

fn sine_wave(sample: usize, frequency: f64, sample_rate: u32) -> f64 {
    (2.0 * PI * frequency * sample as f64 / sample_rate as f64).sin()
}

#[test]
fn blackman_window_is_symmetric_and_bounded() {
    let window = blackman_window(FFT_FRAME_SIZE);

    for (left, right) in window.iter().zip(window.iter().rev()) {
        assert_abs_diff_eq!(left, right, epsilon = 1e-14);
        assert!((-1e-14..=1.0).contains(left));
    }
}

#[test]
fn downsample_keeps_every_nth_sample() {
    assert_eq!(downsample(&[0.0, 1.0, 2.0, 3.0, 4.0], 2), [0.0, 2.0, 4.0]);
    assert_eq!(downsample(&[0.0, 1.0, 2.0], 1), [0.0, 1.0, 2.0]);
}

#[test]
fn mixxx_rechunking_is_independent_of_decoder_packet_sizes() {
    assert_eq!(MIXXX_ANALYSIS_FRAMES_PER_CHUNK, 4096);

    let sample_rate = 22_050;
    let samples: Vec<f64> = (0..15_000)
        .map(|sample| {
            sine_wave(sample, 261.6256, sample_rate)
                + sine_wave(sample, 329.6276, sample_rate)
                + sine_wave(sample, 391.9954, sample_rate)
        })
        .collect();
    let finder = KeyFinder::new();

    let mut whole_workspace = Workspace::new(sample_rate).unwrap();
    let mut whole_pending = Vec::new();
    finder
        .consume_mixxx_sized_chunks(&mut whole_workspace, &mut whole_pending, &samples)
        .unwrap();
    finder
        .flush_analysis_chunk(&mut whole_workspace, &mut whole_pending)
        .unwrap();
    finder.final_chromagram(&mut whole_workspace).unwrap();
    let whole = finder.detection_from_workspace(&whole_workspace).unwrap();

    let mut packeted_workspace = Workspace::new(sample_rate).unwrap();
    let mut packeted_pending = Vec::new();
    for packet in samples.chunks(997) {
        finder
            .consume_mixxx_sized_chunks(&mut packeted_workspace, &mut packeted_pending, packet)
            .unwrap();
    }
    finder
        .flush_analysis_chunk(&mut packeted_workspace, &mut packeted_pending)
        .unwrap();
    finder.final_chromagram(&mut packeted_workspace).unwrap();
    let packeted = finder
        .detection_from_workspace(&packeted_workspace)
        .unwrap();

    assert_eq!(whole.key, packeted.key);
    for (whole_band, packeted_band) in whole.chroma.iter().zip(&packeted.chroma) {
        assert_abs_diff_eq!(whole_band, packeted_band, epsilon = 1e-12);
    }
}

#[test]
fn centred_fir_uses_look_behind_and_look_ahead() {
    let filter = LowPassFilter {
        coefficients: vec![1.0, 2.0, 3.0, 2.0, 1.0],
        gain: 9.0,
    };

    let output = filter.apply(&[1.0, 2.0, 3.0, 4.0]);

    assert_abs_diff_eq!(output[0], 10.0 / 9.0, epsilon = 1e-14);
    assert_abs_diff_eq!(output[1], 18.0 / 9.0, epsilon = 1e-14);
    assert_abs_diff_eq!(output[2], 22.0 / 9.0, epsilon = 1e-14);
    assert_abs_diff_eq!(output[3], 20.0 / 9.0, epsilon = 1e-14);
}

#[test]
fn low_pass_coefficients_are_symmetric() {
    let filter = LowPassFilter::new(160, 44_100, 2_000.0, 2_048).unwrap();

    assert_eq!(filter.coefficients.len(), 161);
    // Checkpoints from libkeyfinder's Fisher-coefficient regression test.
    assert_abs_diff_eq!(filter.coefficients[0], -0.002_297_986_4, epsilon = 1e-9);
    assert_abs_diff_eq!(filter.coefficients[40], -0.044_435_670_5, epsilon = 1e-9);
    assert_abs_diff_eq!(filter.coefficients[80], 0.995_910_644_5, epsilon = 1e-9);
    for (left, right) in filter
        .coefficients
        .iter()
        .zip(filter.coefficients.iter().rev())
    {
        assert_abs_diff_eq!(left, right, epsilon = 1e-12);
    }
}

#[test]
fn low_pass_validates_filter_parameters() {
    assert!(LowPassFilter::new(161, 44_100, 2_000.0, 2_048).is_err());
    assert!(LowPassFilter::new(514, 44_100, 2_000.0, 2_048).is_err());
    assert!(LowPassFilter::new(160, 0, 2_000.0, 2_048).is_err());
    assert!(LowPassFilter::new(160, 44_100, 0.0, 2_048).is_err());
}

#[test]
fn low_pass_impulse_is_aligned_to_its_input() {
    let filter = LowPassFilter::new(160, 44_100, 2_000.0, 2_048).unwrap();
    let mut input = vec![0.0; 401];
    input[200] = 1.0;

    let output = filter.apply(&input);
    let peak = output
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| left.abs().total_cmp(&right.abs()))
        .map(|(index, _)| index)
        .unwrap();

    assert_eq!(peak, 200);
    for offset in 0..=80 {
        assert_abs_diff_eq!(output[200 - offset], output[200 + offset], epsilon = 1e-12);
    }
}

#[test]
fn low_pass_preserves_low_frequencies_and_rejects_high_frequencies() {
    let sample_rate = 44_100;
    let filter = LowPassFilter::new(160, sample_rate, 6_500.0, 2_048).unwrap();
    let low: Vec<f64> = (0..sample_rate as usize)
        .map(|sample| sine_wave(sample, 800.0, sample_rate))
        .collect();
    let high: Vec<f64> = (0..sample_rate as usize)
        .map(|sample| sine_wave(sample, 21_000.0, sample_rate))
        .collect();

    let filtered_low = filter.apply(&low);
    let filtered_high = filter.apply(&high);
    let interior = 80..(sample_rate as usize - 80);
    let maximum_low_error = interior
        .clone()
        .map(|index| (filtered_low[index] - low[index]).abs())
        .fold(0.0_f64, f64::max);
    let maximum_high = interior
        .map(|index| filtered_high[index].abs())
        .fold(0.0_f64, f64::max);

    assert!(
        maximum_low_error < 0.05,
        "maximum low-frequency error: {maximum_low_error}"
    );
    assert!(
        maximum_high < 0.05,
        "maximum rejected magnitude: {maximum_high}"
    );
}

#[test]
fn chroma_transform_validates_analysis_rate() {
    assert!(ChromaTransform::new(0).is_err());
    assert!(ChromaTransform::new(3_000).is_err());
    assert!(ChromaTransform::new(44_100).is_err());
    assert!(ChromaTransform::new(4_410).is_ok());
}

#[test]
fn chromagram_collapse_averages_hops() {
    let mut first = vec![0.0; BANDS];
    let mut second = vec![0.0; BANDS];
    first[3] = 2.0;
    second[3] = 4.0;
    second[7] = 6.0;

    let collapsed = collapse_chromagram(&[first, second]);

    assert_abs_diff_eq!(collapsed[3], 3.0, epsilon = 1e-14);
    assert_abs_diff_eq!(collapsed[7], 3.0, epsilon = 1e-14);
}

#[test]
fn classifier_detects_silence_and_basic_triads() {
    let classifier = KeyClassifier::new();
    let silence = vec![0.0; BANDS];
    assert_eq!(classifier.classify(&silence).unwrap().0, Key::Silence);

    let mut c_major = vec![0.0; BANDS];
    c_major[24] = 1.0; // C
    c_major[28] = 1.0; // E
    c_major[31] = 1.0; // G
    assert_eq!(classifier.classify(&c_major).unwrap().0, Key::CMajor);

    let mut a_minor = vec![0.0; BANDS];
    a_minor[33] = 1.0; // A
    a_minor[36] = 1.0; // C
    a_minor[40] = 1.0; // E
    assert_eq!(classifier.classify(&a_minor).unwrap().0, Key::AMinor);
}

#[test]
fn cosine_similarity_is_scale_invariant() {
    let profile = ToneProfile::new(&TONE_PROFILE_MAJOR).unwrap();
    let input = TONE_PROFILE_MAJOR.clone();
    let scaled: Vec<f64> = input.iter().map(|value| value * 7.0).collect();

    assert_abs_diff_eq!(
        profile.cosine_similarity(&input, 0).unwrap(),
        profile.cosine_similarity(&scaled, 0).unwrap(),
        epsilon = 1e-14
    );
}

#[test]
fn tone_profile_validates_vector_sizes() {
    assert!(ToneProfile::new(&[0.0; BANDS - 1]).is_err());

    let profile = ToneProfile::new(&[1.0; BANDS]).unwrap();
    assert!(profile.cosine_similarity(&[0.0; BANDS - 1], 0).is_err());
}
