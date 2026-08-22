use std::f64::consts::PI;
use std::hint::black_box;
use std::time::Duration;

use criterion::{Criterion, SamplingMode, Throughput, criterion_group, criterion_main};
use keyfinder_rs::{Key, KeyFinder};

const SAMPLE_RATE: u32 = 44_100;
const SONG_SECONDS: usize = 60;
const CHORD_SECONDS: f64 = 1.5;
const BEAT_SECONDS: f64 = 0.5;

const C_MAJOR_POP: [[i32; 3]; 5] = [
    [60, 64, 67], // I
    [57, 60, 64], // vi
    [65, 69, 72], // IV
    [67, 71, 74], // V
    [60, 64, 67], // I
];

const C_MINOR_PROGRESSIVE: [[i32; 3]; 5] = [
    [60, 63, 67], // i
    [56, 60, 63], // VI
    [53, 56, 60], // iv
    [55, 58, 62], // v
    [60, 63, 67], // i
];

struct SongFixture {
    name: &'static str,
    progression: &'static [[i32; 3]],
    expected_key: Key,
    noise_seed: u64,
}

fn midi_frequency(note: i32) -> f64 {
    440.0 * 2.0_f64.powf((note as f64 - 69.0) / 12.0)
}

fn sine_wave(sample: usize, frequency: f64) -> f64 {
    (2.0 * PI * frequency * sample as f64 / SAMPLE_RATE as f64).sin()
}

fn deterministic_noise(sample: usize, seed: u64) -> f64 {
    let mut value = (sample as u64)
        .wrapping_add(seed)
        .wrapping_add(0x9e37_79b9_7f4a_7c15);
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

/// Build an exact one-minute mono song with chords, bass, harmonics, drums,
/// alternating dynamics, and a deterministic broadband noise floor.
fn synthesize_song(progression: &[[i32; 3]], noise_seed: u64) -> Vec<f64> {
    let sample_count = SONG_SECONDS * SAMPLE_RATE as usize;
    let chord_samples = (CHORD_SECONDS * SAMPLE_RATE as f64) as usize;
    let mut output = Vec::with_capacity(sample_count);

    for sample_index in 0..sample_count {
        let chord_index = sample_index / chord_samples;
        let chord_position = sample_index % chord_samples;
        let chord_time = chord_position as f64 / SAMPLE_RATE as f64;
        let global_time = sample_index as f64 / SAMPLE_RATE as f64;
        let chord = progression[chord_index % progression.len()];
        let dynamics = [0.82, 0.67, 0.76, 0.70, 0.90][chord_index % 5];

        let mut tonal = 0.0;
        for note in chord {
            let frequency = midi_frequency(note);
            tonal += sine_wave(sample_index, frequency);
            tonal += 0.24 * sine_wave(sample_index, frequency * 2.0);
            tonal += 0.08 * sine_wave(sample_index, frequency * 3.0);
        }
        let bass = 0.65 * sine_wave(sample_index, midi_frequency(chord[0] - 12));
        let mut mixed = chord_envelope(chord_time) * dynamics * (tonal / 4.5 + bass);

        let beat = (global_time / BEAT_SECONDS).floor() as usize;
        let beat_time = global_time % BEAT_SECONDS;
        let kick_frequency = 72.0 - 24.0 * (beat_time / 0.16).clamp(0.0, 1.0);
        let kick = if beat_time < 0.16 {
            0.42 * (-24.0 * beat_time).exp() * (2.0 * PI * kick_frequency * beat_time).sin()
        } else {
            0.0
        };
        let snare = if beat % 4 == 1 || beat % 4 == 3 {
            0.22 * (-28.0 * beat_time).exp() * deterministic_noise(sample_index, noise_seed)
        } else {
            0.0
        };
        let hat_time = global_time % 0.25;
        let high_noise = deterministic_noise(sample_index, noise_seed.wrapping_add(1))
            - deterministic_noise(sample_index.saturating_sub(1), noise_seed.wrapping_add(1));
        let hi_hat = 0.06 * (-55.0 * hat_time).exp() * high_noise;
        let noise_floor =
            0.015 * deterministic_noise(sample_index + 17, noise_seed.wrapping_add(2));

        mixed += kick + snare + hi_hat + noise_floor;
        output.push(mixed);
    }

    output
}

fn benchmark_synthetic_songs(criterion: &mut Criterion) {
    let finder = KeyFinder::new();
    let fixtures = [
        SongFixture {
            name: "c_major_pop_with_drums_and_noise",
            progression: &C_MAJOR_POP,
            expected_key: Key::CMajor,
            noise_seed: 0x1234_5678,
        },
        SongFixture {
            name: "c_minor_progressive_with_drums_and_noise",
            progression: &C_MINOR_PROGRESSIVE,
            expected_key: Key::CMinor,
            noise_seed: 0x8765_4321,
        },
    ];

    // Generate and validate fixtures outside the timed loops. A benchmark should
    // fail loudly if a future synthesis change stops representing its named key.
    let songs = fixtures.map(|fixture| {
        let samples = synthesize_song(fixture.progression, fixture.noise_seed);
        let detected = finder
            .detect_samples(&samples, SAMPLE_RATE)
            .expect("synthetic benchmark fixture should be detectable");
        assert_eq!(detected.key, fixture.expected_key);
        (fixture.name, samples)
    });

    let mut group = criterion.benchmark_group("detect_samples/60_second_synthetic_song");
    group.sampling_mode(SamplingMode::Flat);

    for (name, samples) in &songs {
        group.throughput(Throughput::Elements(samples.len() as u64));
        group.bench_function(*name, |bencher| {
            bencher.iter(|| {
                let detection = finder
                    .detect_samples(black_box(samples.as_slice()), SAMPLE_RATE)
                    .expect("synthetic benchmark fixture should be detectable");
                black_box(detection)
            });
        });
    }

    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .sample_size(10)
        .warm_up_time(Duration::from_secs(2))
        .measurement_time(Duration::from_secs(10));
    targets = benchmark_synthetic_songs
}
criterion_main!(benches);
