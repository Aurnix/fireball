# HF bench channel reference

The 2.7 kHz bench models a complete exchange leg in 9,600 Hz complex baseband.
Every frame in that leg sees the same evolving propagation path. These are
repeatable simulation scenarios. A rate measured on a dominant path cannot
establish a sustained rate on fading skywave.

## Select a path

| Profile | First path | Echo mean power¹ | Differential delay | Doppler spread² | Radio model |
| --- | --- | ---: | ---: | ---: | --- |
| `awgn` | Constant | None | — | — | Off |
| `stable` | Specular | −20 dB | 0.20 ms | 0.10 Hz | Stable |
| `drift` | Specular | −12 dB | 0.50 ms | 0.50 Hz | Drift |
| `good` | Rayleigh | 0 dB | 0.50 ms | 0.10 Hz | Off |
| `moderate` | Rayleigh | 0 dB | 1.00 ms | 0.50 Hz | Off |
| `poor` | Rayleigh | 0 dB | 2.00 ms | 1.00 Hz | Off |
| `skywave` | Rayleigh | 0 dB | 0.50 ms | 0.10 Hz | Stable |

¹ Relative to the first path. Expected powers sum to unity before superposition.
All echoes are independently scattered. A constant first path represents a
dominant component such as a short ground-wave path.

² The full 2σ width of each scattered path's Gaussian Doppler spectrum.
Good, moderate and poor use the mid-latitude quiet, moderate and disturbed settings
from [ITU-R F.1487, Annex 3, sections 1 and 3.1–3.3](https://www.itu.int/dms_pubrec/itu-r/rec/f/R-REC-F.1487-0-200005-I!!PDF-E.pdf#page=11).
Both taps fade independently with equal mean power, identical Doppler widths
and zero center-frequency shifts. The local name `poor` refers to the mid-latitude
disturbed case. The older F.520 poor case uses a wider 1.5 Hz spread.
A quiet skywave path can still exhibit deep
frequency-selective nulls and outages. The skywave case combines those same
quiet-path taps with the stable radio model. The first three rows are engineering
controls or stress scenarios, with settings chosen for this bench.

## Clock and level conventions

```python
import numpy as np
from hf_ai_modem.hfbench.channel import apply, describe

# A unit-power tone illustrates the API. Replace it with a whole modem burst.
iq = np.pad(np.ones(9600, dtype=np.complex64), 240)
settings = describe("stable")
received = apply(iq, "stable", 30, 42, start_s=12.5, reference_power=1.0)
```

* Use the same seed and absolute elapsed time for each leg of a link, counting
  silence, retransmissions and turnaround. Use independent seeds to represent
  independent links. Channel state is indexed directly by time. Repeating an
  identical call reproduces the same noise and fade.
* On a same-frequency return leg, keep the seed and set `reverse=True`.
  Both receivers see the same time-varying scatter process sampled at the time
  of each leg. Relative carrier phase and frequency error, including wander,
  change sign. The sample-clock map is inverted. Each receiver has its own
  noise and impulse sequence. This assumes reciprocal propagation, a shared
  TX/RX clock per station, and equal nominal levels in each direction.
* Include leading and trailing guard samples. The output length equals the input
  length. Allow the echo, FIR transients, and accumulated clock slip at both
  edges. A 25 ms guard at each edge accommodates the supplied profiles through
  120 seconds. Process adjacent frames together. Independent calls assume zeros
  outside their input, so cutting in the middle of a frame can alter edge samples.
  The exchange simulator uses `burst_capture=True`. On each radio switch it
  places the recording in 40 ms buffer steps around that leg, keeping the
  initial sample offset within ±20 ms of the 50 ms guard even in a long file
  test. Clock rate, fractional timing, phase, scatter and noise remain on
  the same time axis. The receiver must find the burst in each recording.
* `reference_power` is the nominal active transmit mean of `abs(iq)**2` before
  any impairment. The default uses the entire supplied leg including silence.
  Supply a fixed reference for comparisons with different guards or long gaps.
  SNR refers to this power relative to white noise in 2,500 Hz. The complex
  sample noise variance is `reference_power × 9600 / 2500 × 10^(−SNR/10)`.
  The noise floor stays fixed during fades. No per-frame gain adjustment occurs.
* Optional `impulses_per_s` adds independent short impulses to white noise.
  Each sample has probability `impulses_per_s / 9600` of an extra complex
  Gaussian draw. Its mean power relative to nominal signal is `impulse_db`,
  default +15 dB. All profiles start with this impairment disabled.

## Signal chain

The stable, drift and skywave presets use the following synthetic radio pair.
Their parameters describe useful controlled test cases. No particular rig
has been characterized by these values.

| Setting | Stable | Drift |
| --- | ---: | ---: |
| TX saturation headroom | 12 dB | 11 dB |
| Carrier error magnitude | 3 Hz | 12 Hz |
| Sinusoidal wander, peak / period | 0.5 Hz / 100 s | 2 Hz / 60 s |
| Relative sample clock magnitude | 10 ppm | 30 ppm |
| RX filter tilt across ±1,200 Hz | 0.7 dB | 1.4 dB |

1. The TX stage uses unity small-signal gain and a memoryless
   [Rapp AM/AM response](https://www.mathworks.com/help/simrf/gs/noise-and-nonlinearities-in-idelaized-amplifier-and-mixer-blocks.html)
   with smoothness 3. Headroom defines the asymptotic saturation power above
   the nominal input. The model adds no phase distortion.
2. Each diffuse path begins as a circular complex Gaussian process.
   Filtering white innovations with an energy-normalized Gaussian impulse
   response `exp(−(πDt)²)` gives a power spectrum proportional to
   `exp(−2(f/D)²)` for spread `D`. A 97-point kernel at `24D` samples/s
   and cubic Hermite interpolation yield time-varying taps. A windowed sinc
   realizes fractional propagation delay. No FFT duration or normalization of
   a finite fade controls the Doppler width.
3. The radio presets integrate signed carrier error and wander into continuous
   phase. Initial phase, wander phase, initial timing within ±0.5 sample,
   clock sign and carrier sign come from the seed. Noise and any impulses are
   added at the receiver input.
4. A linear-phase FIR with centered latency emulates an asymmetric RX filter.
   It rolls off to about −3 to −4 dB at ±1,350 Hz and below −80 dB at
   ±1,600 Hz. Cubic interpolation implements the sample clock. A positive
   clock error reads progressively later input samples, so bursts arrive earlier.

The channel omits AGC and ALC dynamics, oscillator phase noise, competing
stations and antenna effects. The propagation tests use stationary statistics
and the PA model runs at baseband sample rate. These tests cannot establish
transmit spectral compliance, actual device latency or field reliability.

## Check calibration

```sh
python -m pytest -q tests/test_hfbench_channel.py
```

The test measures in-band noise by FFT, checks the phase of each fractional
delay, verifies continuity across gaps, and checks independent paths and
deep fades. At seed 42, 72,000 tap samples at `24D` samples/s gave measured
2σ widths of **0.09985, 0.49923 and 0.99852 Hz**. Tap mean power was 1.007,
with approximately 9.4% of samples below one tenth of nominal power.

For the TX limiter alone, one million unit-power complex Gaussian samples
(`_gaussian(42, 8, 0, 1_000_000)`) gave 12.35 dB input peak-to-average power.
Stable and drift reduced this to 11.16 and 10.53 dB. Relative RMS errors
without gain correction were −51.0 and −45.6 dB. Actual waveforms vary.

The tap audit measures generator statistics. For formal link BER testing,
[ITU-R F.1487, Annex 3, section 6](https://www.itu.int/rec/R-REC-F.1487-0-200005-I/en)
recommends at least the greater of `3000 / D` and `100 / (BER × bit/s)`
seconds. A shorter throughput trial must report its duration, seed, delivery
failures and channel assumptions.
