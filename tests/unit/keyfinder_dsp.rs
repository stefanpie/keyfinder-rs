use approx::{assert_abs_diff_eq, assert_relative_eq};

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
fn in_memory_analysis_matches_arbitrary_decoder_packet_sizes() {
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

    let whole = finder.detect_samples(&samples, sample_rate).unwrap();
    let mut packeted_workspace = Workspace::new(sample_rate).unwrap();
    for packet in samples.chunks(997) {
        finder
            .progressive_chromagram(&mut packeted_workspace, packet, false)
            .unwrap();
    }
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
    assert!(
        classifier
            .rank(&silence)
            .unwrap()
            .iter()
            .all(|x| x.1 == 0.0)
    );

    let mut c_major = vec![0.0; BANDS];
    c_major[24] = 1.0; // C
    c_major[28] = 1.0; // E
    c_major[31] = 1.0; // G
    assert_eq!(classifier.rank(&c_major).unwrap()[0].0, Key::CMajor);

    let mut a_minor = vec![0.0; BANDS];
    a_minor[33] = 1.0; // A
    a_minor[36] = 1.0; // C
    a_minor[40] = 1.0; // E
    assert_eq!(classifier.rank(&a_minor).unwrap()[0].0, Key::AMinor);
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

#[test]
fn streaming_matches_whole_recording_fir_and_decimation() {
    let finder = KeyFinder::new();
    for rate in [
        8000, 11025, 16000, 22050, 32000, 44100, 48000, 88200, 96000, 192000,
    ] {
        let input: Vec<_> = (0..15371)
            .map(|i| 0.2 + sine_wave(i, 440.0, rate))
            .collect();
        let reference = Workspace::new(rate).unwrap();
        let centred: Vec<_> = input.iter().map(|x| x - input[0]).collect();
        let stride = reference.plan.downsample_factor;
        let mut expected = downsample(&reference.plan.lpf.apply(&centred), stride);
        // The DC blocker runs on the decimated signal, one sample at a time here.
        let mut dc = 0.0;
        for x in &mut expected {
            *x -= dc;
            dc += reference.plan.dc_blocker.alpha * *x;
        }
        for size in [1, 79, 512, 4096, 8192, input.len()] {
            let mut w = Workspace::new(rate).unwrap();
            for chunk in input.chunks(size) {
                finder.progressive_chromagram(&mut w, chunk, false).unwrap();
            }
            finder.progressive_chromagram(&mut w, &[], true).unwrap();
            assert_eq!(w.channels[0].preprocessed_buffer.len(), expected.len());
            for (actual, target) in w.channels[0].preprocessed_buffer.iter().zip(&expected) {
                assert_abs_diff_eq!(actual, target, epsilon = 1e-12);
            }
        }
    }
}

#[test]
fn consistency_weights_disagreeing_sections_and_ignores_silence() {
    let mut hops = vec![TONE_PROFILE_MAJOR.clone(); 8];
    hops.extend(vec![TONE_PROFILE_MINOR.clone(); 8]);
    hops.extend(vec![vec![0.0; BANDS]; 8]);
    let classifier = KeyClassifier::new();
    let winner = classifier.rank(&hops[0]).unwrap()[0].0;
    let agreement = classifier.consistency(&hops, winner).unwrap();
    assert!(agreement > 0.0 && agreement < 1.0);
}

#[test]
fn stereo_chroma_is_mean_of_independent_channel_chromas() {
    let finder = KeyFinder::new();
    let rate = 22050;
    let left: Vec<_> = (0..93001).map(|i| sine_wave(i, 261.63, rate)).collect();
    let right: Vec<_> = (0..93001)
        .map(|i| 0.6 * sine_wave(i, 392.0, rate))
        .collect();
    let stereo: Vec<_> = left
        .iter()
        .zip(&right)
        .flat_map(|(&l, &r)| [l, r])
        .collect();
    let mut workspace = Workspace::new(rate).unwrap();
    workspace.channels.resize(2, workspace.channels[0].clone());
    for packet in stereo.chunks(997 * 2) {
        finder
            .progressive_chromagram(&mut workspace, packet, false)
            .unwrap();
    }
    finder.final_chromagram(&mut workspace).unwrap();
    let actual = collapse_chromagram(&workspace.chromagram);
    let a = finder.detect_samples(&left, rate).unwrap();
    let b = finder.detect_samples(&right, rate).unwrap();
    for (value, (l, r)) in actual.iter().zip(a.chroma.iter().zip(&b.chroma)) {
        assert_abs_diff_eq!(*value, (l + r) / 2.0, epsilon = 1e-8);
    }
}

#[test]
fn planar_input_matches_interleaved_conversion_across_packets() {
    use symphonia::core::audio::{AudioSpec, layouts::CHANNEL_LAYOUT_STEREO};

    // Values with low bits that disappear during Symphonia's f32 conversion.
    let mut buffer = AudioBuffer::new(AudioSpec::new(44100, CHANNEL_LAYOUT_STEREO), 4);
    for frame in [
        [i32::MIN, i32::MAX],
        [1, -7],
        [123456789, -987654321],
        [0, 0],
    ] {
        buffer.render(Some(1), &frame);
    }
    let decoded = GenericAudioBufferRef::S32(&buffer);
    let mut interleaved = vec![0.0_f32; decoded.samples_interleaved()];
    decoded.copy_to_slice_interleaved(&mut interleaved);
    for count in [1, 2] {
        let mut direct = Workspace::new(44100).unwrap();
        direct.channels.resize(count, direct.channels[0].clone());
        let mut reference = direct.channels.clone();
        let mut signal = false;
        let mut samples = Vec::new();
        crate::audio::convert_samples(&interleaved, if count == 1 { 2 } else { 1 }, &mut samples);
        for _ in 0..2 {
            direct.append_decoded(decoded.clone()).unwrap();
            for (index, channel) in reference.iter_mut().enumerate() {
                let own: Vec<_> = samples.iter().skip(index).step_by(count).copied().collect();
                append_centred(
                    std::slice::from_mut(channel),
                    [own.iter().copied()],
                    &mut signal,
                )
                .unwrap();
                assert_eq!(direct.channels[index].filter_buffer, channel.filter_buffer);
            }
            assert_eq!(direct.has_signal, signal);
        }
    }
}

#[test]
fn planar_surround_downmix_preserves_all_channels() {
    use symphonia::core::audio::{AudioSpec, layouts::CHANNEL_LAYOUT_5P1};

    let mut buffer = AudioBuffer::new(AudioSpec::new(48000, CHANNEL_LAYOUT_5P1), 7);
    buffer.render_silence(Some(1));
    for i in 0..6 {
        let mut frame = [0.0_f32; 6];
        frame[i] = (i + 1) as f32 / 8.0;
        buffer.render(Some(1), &frame);
    }
    let mut workspace = Workspace::new(48000).unwrap();
    workspace
        .append_decoded(GenericAudioBufferRef::F32(&buffer))
        .unwrap();
    let mut reference = Channel::default();
    let mut signal = false;
    append_centred(
        std::slice::from_mut(&mut reference),
        [(0..7).map(|i| i as f64 / 48.0)],
        &mut signal,
    )
    .unwrap();
    assert_eq!(
        &workspace.channels[0].filter_buffer[LPF_ORDER / 2..],
        reference.filter_buffer
    );
    assert_eq!(workspace.has_signal, signal);
}

#[test]
fn magnitude_passes_overwrite_old_hops_and_match_per_channel_scaling() {
    let bins: Vec<_> = (0..=FFT_FRAME_SIZE / 2)
        .map(|i| Complex::new((i as f64).sin(), (0.7 * i as f64).cos()))
        .collect();
    let other: Vec<_> = bins.iter().rev().copied().collect();
    let mut actual = vec![f64::NAN; bins.len()];
    for channels in [2, 1] {
        let mut reference = vec![0.0; bins.len()];
        for (index, spectrum) in [&bins, &other].into_iter().take(channels).enumerate() {
            accumulate_magnitudes(&mut actual, spectrum, index, channels);
            for (out, bin) in reference.iter_mut().zip(spectrum) {
                *out += (bin.re * bin.re + bin.im * bin.im).sqrt() / channels as f64;
            }
            assert_eq!(actual, reference);
        }
    }
}

#[test]
fn spectral_stats_match_separate_reductions_and_last_peak() {
    let mut magnitudes: Vec<_> = (0..8193).map(|i| (i as f64).sin().abs()).collect();
    let (start, end) = (117, 7129);
    magnitudes[0] = 1e6;
    magnitudes[start] = 2.0;
    magnitudes[start + 1] = 0.0;
    magnitudes[start + 2] = 1e-160;
    magnitudes[end - 1] = 2.0;
    let band = &magnitudes[start..end];
    let stats = spectral_stats(&magnitudes, start, end);
    assert_eq!(stats.peak, band.len() - 1);
    // Lane summation and batched logarithms differ only by rounding.
    let power = |x: &f64| x * x;
    let total: f64 = magnitudes.iter().map(power).sum();
    let energy: f64 = band.iter().map(power).sum();
    let log_sum: f64 = band
        .iter()
        .map(|x| (x * x).max(f64::MIN_POSITIVE).ln())
        .sum();
    assert_relative_eq!(stats.total, total, max_relative = 1e-12);
    assert_relative_eq!(stats.energy, energy, max_relative = 1e-12);
    assert_relative_eq!(stats.log_sum, log_sum, max_relative = 1e-12);
    magnitudes[start..end].fill(0.0);
    let silent = spectral_stats(&magnitudes, start, end);
    assert_eq!((silent.energy, silent.total), (0.0, 0.0));
}

#[test]
fn packed_layout_matches_reference_at_tile_edges() {
    let finder = KeyFinder::new();
    for rate in [
        22050, 24000, 28000, 32000, 36000, 40000, 44100, 48000, 88200, 96000, 192000,
    ] {
        let reference = Workspace::new(rate).unwrap();
        let stride = reference.plan.downsample_factor;
        let input: Vec<_> = (0..12345).map(|i| 0.1 + sine_wave(i, 440., rate)).collect();
        // Single-frame calls always use the scalar fallback.
        let mut scalar = reference;
        for sample in input.chunks(1) {
            finder
                .progressive_chromagram(&mut scalar, sample, false)
                .unwrap();
        }
        finder
            .progressive_chromagram(&mut scalar, &[], true)
            .unwrap();
        let expected = &scalar.channels[0].preprocessed_buffer;
        for n in [63, 64, 65, 127, 128, 255, 256, 257, 512] {
            let mut w = Workspace::new(rate).unwrap();
            for packet in input.chunks(n * stride + 1) {
                finder
                    .progressive_chromagram(&mut w, packet, false)
                    .unwrap();
            }
            finder.progressive_chromagram(&mut w, &[], true).unwrap();
            let actual = &w.channels[0].preprocessed_buffer;
            assert_eq!(expected.len(), actual.len());
            for (a, b) in expected.iter().zip(actual) {
                assert_abs_diff_eq!(a, b, epsilon = 1e-12);
            }
        }
    }
}
