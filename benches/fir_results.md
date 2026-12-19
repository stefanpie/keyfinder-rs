# FIR experiments on Apple Silicon

## Production implementation

The filter now combines 80 mirrored tap pairs and one centre tap. Averaging
the two coefficients in each pair preserves symmetry despite rounding in the
inverse FFT. The filter uses 81 multiplications per output before gain
normalization. For decimation factors 5–11 and at least 64 available outputs,
it groups samples by phase and computes 16 outputs together. The fallback
uses the same order of operations for shorter blocks and other sample rates.

This changes rounding compared with the original 161-tap sum. All 60 key
labels matched across 20 MP3s and 10 generated fixtures in mono and stereo.
The largest absolute difference in confidence was 2.71e−15. Pipelined and
standard decoding produced identical JSON for the combined implementation.

Median end-to-end times in seconds for six MP3s, one worker and three
alternating runs of each release binary follow. The two isolated speedups
below cannot be added together.

| Mode | Original | Combined | Time change |
|---|---:|---:|---:|
| Mono | 1.6445 | 1.6012 | −2.6% |
| Stereo | 2.1321 | 2.0442 | −4.1% |
| Pipeline mono | 1.1903 | 1.1973 | +0.6% |
| Pipeline stereo | 1.1712 | 1.1826 | +1.0% |

## Earlier experiments

The [experimental patch](fir_layout.patch) records the original phase-only
prototype against the pre-optimization source. It retains the original
summation order and predates the combined implementation. No explicit SIMD
was added.

### End-to-end measurements

Release build, one file worker, six local MP3s, four runs per mode with
alternating order. Times are median seconds for the entire batch. Each
candidate had its own baseline runs. All CLI JSON comparisons were exact.

| Mode | Baseline | Phase layout | Baseline | Fixed stride |
|---|---:|---:|---:|---:|
| Mono | 1.677 | 1.653 | 1.687 | 1.715 |
| Stereo | 2.187 | 2.093 | 2.171 | 2.146 |
| Pipeline mono | 1.203 | 1.197 | 1.203 | 1.205 |
| Pipeline stereo | 1.181 | 1.182 | 1.183 | 1.180 |

The layout helped most with standard stereo. Pipeline changes were below
0.5% in either direction, too small to distinguish from timing noise. The
patch uses the existing path for fewer than 64 available outputs or strides
outside 5–11. It needs up to 24.75 KiB of extra scratch space per active
file plus cached phase offsets.

### Isolated FIR measurements

Rust 1.100.1, arm64, release settings. Each trial processed 230,400 synthetic
samples in packets of 1,152 or 4,096 at 22.05, 44.1, 48, 88.2, 96 and 192 kHz.
Each cell below summarizes 12 packet-size and sample-rate combinations.
For each combination, compare median nanoseconds per output over seven
runs against the eight-output runtime-stride kernel, then take the median
percentage change. Negative means less time. These tests exclude the decoder,
DC removal, FFT and classification.

| Outputs per iteration | Runtime stride | Fixed stride |
|---:|---:|---:|
| 2 | +79.9% | +82.8% |
| 4 | +25.8% | +25.2% |
| 8 | 0% | −3.0% |
| 12 | +4.2% | −1.7% |
| 16 | +15.3% | +4.4% |
| 24 | +27.3% | +17.4% |
| 32 | +192.6% | +186.3% |

| Alternative | Time change |
|---|---:|
| Copy overlap in place | +0.2% |
| Separate history | +0.6% |
| Preallocated buffer with in-place copy | −0.1% |
| Sliding buffer compacted every eight packets | +0.9% |
| Phase layout, 8 outputs | +0.1% |
| Phase layout, 16 outputs | −13.6% |
| Phase layout, 24 outputs | −2.4% |
| Phase layout, 32 outputs | −6.5% |
| Mirrored coefficient pairs | −15.5% |
| Phase-wise partial sums | +16.1% |
| Phase layout with reordered taps, 16 outputs | −13.5% |

Phase layout timings include packing the samples. At 192 kHz that overhead
made the 16-output variant slower, hence the fallback. At 44.1 kHz the
16-output layout reduced FIR time by 21% and 28% for the two packet sizes.

### Numerical tradeoffs

The coefficients were approximately symmetric at all six rates. At 44.1 kHz,
65 of 80 mirrored pairs differed in their low bits. Both the mirrored and
phase-wise partial-sum prototypes kept all 40 key labels on 20 MP3s in mono
and stereo, but each changed numerical results in all 40 cases. Maximum
absolute confidence changes were 4.75e−15 and 4.18e−15 respectively.
The reordered-tap variant also changed sample values in the isolated test.
