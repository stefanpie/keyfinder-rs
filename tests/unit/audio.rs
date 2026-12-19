use approx::assert_abs_diff_eq;

use super::samples_to_mono;

#[test]
fn mono_samples_are_converted_without_reordering() {
    assert_eq!(samples_to_mono(&[-1.0, 0.25, 1.0], 1), [-1.0, 0.25, 1.0]);
}

#[test]
fn interleaved_channels_are_averaged_by_frame() {
    let mono = samples_to_mono(&[1.0, -1.0, 0.5, 0.25], 2);

    assert_abs_diff_eq!(mono[0], 0.0, epsilon = 1e-14);
    assert_abs_diff_eq!(mono[1], 0.375, epsilon = 1e-14);
}

#[test]
fn reusable_conversion_preserves_precision_and_discards_previous_frames() {
    let mut output = vec![99.0; 8];
    let samples = [1.0_f32, 1.0e-8, 0.25, -0.5];
    super::convert_samples(&samples, 2, &mut output);
    assert_eq!(output, [(1.0 + f64::from(samples[1])) / 2.0, -0.125]);
    super::convert_samples(&samples[..3], 3, &mut output);
    assert_eq!(output, [(1.0 + f64::from(samples[1]) + 0.25) / 3.0]);
    super::convert_samples(&samples, 1, &mut output);
    assert_eq!(output, samples.map(f64::from));
}

#[test]
fn pipeline_stops_decoder_on_consumer_error() {
    use std::io::Write;
    // Enough silence to fill the queue if the consumer exits immediately.
    let path = std::env::temp_dir().join(format!("keyfinder-cancel-{}.wav", std::process::id()));
    let mut file = std::fs::File::create_new(&path).unwrap();
    let bytes = 512_000_u32;
    file.write_all(b"RIFF").unwrap();
    file.write_all(&(bytes + 36).to_le_bytes()).unwrap();
    file.write_all(b"WAVEfmt \x10\0\0\0\x01\0\x01\0").unwrap();
    file.write_all(&44100_u32.to_le_bytes()).unwrap();
    file.write_all(&88200_u32.to_le_bytes()).unwrap();
    file.write_all(b"\x02\0\x10\0data").unwrap();
    file.write_all(&bytes.to_le_bytes()).unwrap();
    file.set_len(44 + u64::from(bytes)).unwrap();
    drop(file);
    let mut stream = super::AudioStream::open(&path).unwrap();
    let result = stream.process_pipelined(|_| anyhow::bail!("stop analysis"));
    drop(stream);
    std::fs::remove_file(path).unwrap();
    assert_eq!(result.unwrap_err().to_string(), "stop analysis");
}
