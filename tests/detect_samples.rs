use std::f64::consts::PI;

use keyfinder_rs::{Key, KeyFinder};

const SAMPLE_RATE: u32 = 22_050;
const CHORD_SECONDS: f64 = 1.5;
const SILENCE_SECONDS: f64 = 0.25;
const MAJOR_KEYS_FROM_C: [Key; 12] = [
    Key::CMajor,
    Key::DbMajor,
    Key::DMajor,
    Key::EbMajor,
    Key::EMajor,
    Key::FMajor,
    Key::GbMajor,
    Key::GMajor,
    Key::AbMajor,
    Key::AMajor,
    Key::BbMajor,
    Key::BMajor,
];
const MINOR_KEYS_FROM_C: [Key; 12] = [
    Key::CMinor,
    Key::DbMinor,
    Key::DMinor,
    Key::EbMinor,
    Key::EMinor,
    Key::FMinor,
    Key::GbMinor,
    Key::GMinor,
    Key::AbMinor,
    Key::AMinor,
    Key::BbMinor,
    Key::BMinor,
];

fn sine_wave(sample: usize, frequency: f64, sample_rate: u32) -> f64 {
    (2.0 * PI * frequency * sample as f64 / sample_rate as f64).sin()
}

fn midi_frequency(note: i32) -> f64 {
    440.0 * 2.0_f64.powf((note as f64 - 69.0) / 12.0)
}

fn deterministic_noise(sample: usize) -> f64 {
    let mut value = (sample as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^= value >> 31;
    (value as f64 / u64::MAX as f64) * 2.0 - 1.0
}

fn chord_envelope(chord_time: f64) -> f64 {
    let attack = (chord_time / 0.04).clamp(0.0, 1.0);
    let release = ((CHORD_SECONDS - chord_time) / 0.08).clamp(0.0, 1.0);
    attack * release
}

/// Synthesize a small song from MIDI triads. Each chord contains a bass note,
/// multiple harmonics, an amplitude envelope, and alternating dynamics.
fn synthesize_progression(progression: &[[i32; 3]], add_drums_and_noise: bool) -> Vec<f64> {
    let silence_samples = (SILENCE_SECONDS * SAMPLE_RATE as f64) as usize;
    let chord_samples = (CHORD_SECONDS * SAMPLE_RATE as f64) as usize;
    let musical_samples = chord_samples * progression.len();
    let mut output = vec![0.0; musical_samples + 2 * silence_samples];

    for musical_sample in 0..musical_samples {
        let output_sample = musical_sample + silence_samples;
        let chord_index = musical_sample / chord_samples;
        let chord_position = musical_sample % chord_samples;
        let chord_time = chord_position as f64 / SAMPLE_RATE as f64;
        let global_time = musical_sample as f64 / SAMPLE_RATE as f64;
        let dynamics = [0.82, 0.67, 0.76, 0.70, 0.90][chord_index % 5];
        let envelope = chord_envelope(chord_time);
        let chord = progression[chord_index];

        let mut tonal = 0.0;
        for note in chord {
            let frequency = midi_frequency(note);
            tonal += sine_wave(musical_sample, frequency, SAMPLE_RATE);
            tonal += 0.24 * sine_wave(musical_sample, frequency * 2.0, SAMPLE_RATE);
            tonal += 0.08 * sine_wave(musical_sample, frequency * 3.0, SAMPLE_RATE);
        }
        let bass = 0.65 * sine_wave(musical_sample, midi_frequency(chord[0] - 12), SAMPLE_RATE);
        let mut sample = envelope * dynamics * (tonal / 4.5 + bass);

        if add_drums_and_noise {
            let beat = (global_time / 0.5).floor() as usize;
            let beat_time = global_time % 0.5;
            let kick_frequency = 72.0 - 24.0 * (beat_time / 0.16).clamp(0.0, 1.0);
            let kick = if beat_time < 0.16 {
                0.42 * (-24.0 * beat_time).exp() * (2.0 * PI * kick_frequency * beat_time).sin()
            } else {
                0.0
            };
            let snare = if beat % 4 == 1 || beat % 4 == 3 {
                0.22 * (-28.0 * beat_time).exp() * deterministic_noise(musical_sample)
            } else {
                0.0
            };
            let hat_time = global_time % 0.25;
            let high_noise = deterministic_noise(musical_sample)
                - deterministic_noise(musical_sample.saturating_sub(1));
            let hi_hat = 0.06 * (-55.0 * hat_time).exp() * high_noise;
            let noise_floor = 0.015 * deterministic_noise(musical_sample + 17);
            sample += kick + snare + hi_hat + noise_floor;
        }

        output[output_sample] = sample;
    }

    output
}

fn detect(samples: &[f64]) -> Key {
    KeyFinder::new()
        .detect_samples(samples, SAMPLE_RATE)
        .unwrap()
        .key
}

fn transpose(progression: &[[i32; 3]], semitones: i32) -> Vec<[i32; 3]> {
    progression
        .iter()
        .map(|chord| chord.map(|note| note + semitones))
        .collect()
}

fn assert_progression_in_all_keys(
    progression_in_c: &[[i32; 3]],
    expected_keys: &[Key; 12],
    add_drums_and_noise: bool,
) {
    for (shift, expected_key) in expected_keys.iter().enumerate() {
        let progression = transpose(progression_in_c, shift as i32);
        let song = synthesize_progression(&progression, add_drums_and_noise);
        let detected_key = detect(&song);

        assert_eq!(
            detected_key, *expected_key,
            "wrong key after transposing the C fixture by {shift} semitones"
        );
    }
}

#[test]
fn rejects_empty_audio() {
    assert!(KeyFinder::new().detect_samples(&[], 44_100).is_err());
}

#[test]
fn detects_minor_triads_in_all_keys() {
    let c_minor = [[60, 63, 67]];

    assert_progression_in_all_keys(&c_minor, &MINOR_KEYS_FROM_C, false);
}

#[test]
fn detects_major_chord_progressions_in_all_keys() {
    // I - vi - IV - V - I
    let progression_in_c = [
        [60, 64, 67],
        [57, 60, 64],
        [65, 69, 72],
        [67, 71, 74],
        [60, 64, 67],
    ];

    assert_progression_in_all_keys(&progression_in_c, &MAJOR_KEYS_FROM_C, false);
}

#[test]
fn detects_minor_chord_progressions_in_all_keys() {
    // i - VI - iv - v - i
    let progression_in_c = [
        [60, 63, 67],
        [56, 60, 63],
        [53, 56, 60],
        [55, 58, 62],
        [60, 63, 67],
    ];

    assert_progression_in_all_keys(&progression_in_c, &MINOR_KEYS_FROM_C, false);
}

#[test]
fn detects_major_progressions_in_all_keys_with_drums_and_noise() {
    let progression_in_c = [
        [60, 64, 67],
        [57, 60, 64],
        [65, 69, 72],
        [67, 71, 74],
        [60, 64, 67],
    ];

    assert_progression_in_all_keys(&progression_in_c, &MAJOR_KEYS_FROM_C, true);
}

#[test]
fn detects_minor_progressions_in_all_keys_with_drums_and_noise() {
    let progression_in_c = [
        [60, 63, 67],
        [56, 60, 63],
        [53, 56, 60],
        [55, 58, 62],
        [60, 63, 67],
    ];

    assert_progression_in_all_keys(&progression_in_c, &MINOR_KEYS_FROM_C, true);
}

#[test]
fn rejects_unpitched_or_insufficient_evidence() {
    let finder = KeyFinder::new();
    for constant in [0.0, 0.4] {
        let result = finder
            .detect_samples(&vec![constant; 44100], 44100)
            .unwrap();
        assert_eq!(result.key, Key::Silence);
        assert_eq!(result.confidence, 0.0);
    }
    for hz in [440.0, 3970.0, 0.0] {
        let samples: Vec<_> = (0..88200)
            .map(|i| {
                if hz == 0.0 {
                    deterministic_noise(i)
                } else {
                    (2.0 * PI * hz * i as f64 / 44100.0).cos()
                }
            })
            .collect();
        let result = finder.detect_samples(&samples, 44100).unwrap();
        assert_eq!(
            result.key,
            Key::Unknown,
            "{hz} Hz, strength {}",
            result.tonal_strength
        );
        assert_eq!(result.confidence, 0.0);
    }
}

#[test]
fn dc_offset_preserves_ranked_musical_evidence() {
    let samples = synthesize_progression(
        &[[60, 64, 67], [65, 69, 72], [67, 71, 74], [60, 64, 67]],
        false,
    );
    let finder = KeyFinder::new();
    let result = finder.detect_samples(&samples, SAMPLE_RATE).unwrap();
    let shifted: Vec<_> = samples.iter().map(|x| x + 0.3).collect();
    let other = finder.detect_samples(&shifted, SAMPLE_RATE).unwrap();
    assert_eq!(result.key, Key::CMajor);
    assert_eq!(other.key, result.key);
    assert!((other.confidence - result.confidence).abs() < 1e-10);
    assert_eq!(result.scores.len(), 24);
    assert_eq!(result.scores[0], (result.key, result.similarity));
    assert!(result.scores.windows(2).all(|s| s[0].1 >= s[1].1));
    assert!(result.confidence > 0.0 && result.confidence <= result.similarity);
}

#[test]
fn stereo_preserves_opposite_polarity_music_and_counts_frames() {
    use keyfinder_rs::AudioStream;
    use std::io::Write;
    let samples = synthesize_progression(
        &[[60, 64, 67], [65, 69, 72], [67, 71, 74], [60, 64, 67]],
        false,
    );
    let frames = samples.len() as u32;
    let path = std::env::temp_dir().join(format!("keyfinder-stereo-{}.wav", std::process::id()));
    let mut file = std::fs::File::create_new(&path).unwrap();
    let mut wav = Vec::from(*b"RIFF");
    wav.extend((36 + frames * 4).to_le_bytes());
    wav.extend(b"WAVEfmt \x10\0\0\0\x01\0\x02\0");
    wav.extend(SAMPLE_RATE.to_le_bytes());
    wav.extend((SAMPLE_RATE * 4).to_le_bytes());
    wav.extend(b"\x04\0\x10\0data");
    wav.extend((frames * 4).to_le_bytes());
    for sample in samples {
        let left = (sample.clamp(-1.0, 1.0) * 32767.0) as i16;
        wav.extend(left.to_le_bytes());
        wav.extend((-left).to_le_bytes());
    }
    file.write_all(&wav).unwrap();
    drop(file);
    let detect = |stereo, pipeline| {
        let mut progress = Vec::new();
        let mut stream = AudioStream::open(&path).unwrap();
        let result = KeyFinder::new()
            .with_stereo(stereo)
            .with_pipeline(pipeline)
            .detect_stream_with_progress(
                &mut stream,
                Some(&mut |update| progress.push(update.processed_samples)),
            )
            .unwrap();
        (result, progress)
    };
    for (stereo, expected) in [(false, Key::Silence), (true, Key::CMajor)] {
        let (serial, progress) = detect(stereo, false);
        let (pipelined, pipeline_progress) = detect(stereo, true);
        assert_eq!(serial.key, expected);
        assert_eq!(pipelined.key, expected);
        assert_eq!(pipelined.chroma, serial.chroma);
        assert_eq!(pipelined.scores, serial.scores);
        assert_eq!(pipelined.confidence, serial.confidence);
        assert_eq!(pipeline_progress, progress);
        assert!(progress.is_sorted());
        assert_eq!(progress.last(), Some(&u64::from(frames)));
    }
    // A mono downmix cancels both channels. This fixture verifies the actual
    // CLI and library defaults, including the legacy explicit stereo switch.
    assert_eq!(
        KeyFinder::new().detect_file(&path).unwrap().key,
        Key::CMajor
    );
    let cli = |args: &[&str]| {
        std::process::Command::new(env!("CARGO_BIN_EXE_keyfinder-rs"))
            .arg("--json")
            .args(args)
            .arg(&path)
            .output()
            .unwrap()
    };
    let default = cli(&[]);
    assert!(default.status.success());
    assert_eq!(default.stdout, cli(&["--stereo"]).stdout);
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&default.stdout).unwrap()[0]["key_tag"],
        "C"
    );
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&cli(&["--mono"]).stdout).unwrap()[0]["key_tag"],
        "Silence"
    );
    assert!(!cli(&["--mono", "--stereo"]).status.success());
    std::fs::remove_file(path).unwrap();
}
