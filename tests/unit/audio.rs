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
