# Check the HF audio path

Use a six-second reference WAV to check the audio path before a data trial.
Both commands operate on WAV data. They never open a device, play audio, control
a radio or key a transmitter.

## Start with a file loopback

```sh
python -m hf_ai_modem.hfbench.calibrate generate --output calibration.wav
python -m hf_ai_modem.hfbench.calibrate analyze --input calibration.wav
```

The generator writes a new mono PCM16 file at 48 kHz and refuses overwrites.
The reference should show a marker at 0.500 s, 28 tracked tones, approximately
−15.2 dBFS peak, −20.2 dBFS RMS and nearly flat gain.

For a bench check, use your normal playback and capture tools with a wired
loopback and transmit disabled. Include both chirps in one capture. The gap
before playback can vary. See [receive-only recording](HF_RECORD.md) for an
optional input recorder. The analyzer accepts 1–120 s PCM16 WAV files at
44.1 or 48 kHz up to 16 MiB. It measures stereo channels independently and
reports the preferred channel, numbered from 1.

```sh
python -m hf_ai_modem.hfbench.calibrate analyze --input received.wav
python -m hf_ai_modem.hfbench.calibrate analyze --input received.wav --json
```

Both commands accept `--json`. A successful measurement returns exit code 0
and may include warnings in `guidance`. A missing or unusable burst returns 2.
If detection fails, check capture length, input selection, tuning, sideband
orientation and whether noise reduction or a gate suppressed the reference.

For programmatic use, omit the path with `generate --json` to receive the
base64-encoded WAV in `wav_b64`. Run `analyze --json` without a path to
read raw WAV bytes from standard input. Both use the
`fireball.hfbench.calibration.v1` schema and write the result to standard
output. No temporary file is required.

## Read the measurements

| Reading | Interpretation |
| --- | --- |
| First marker | Estimated start of the rising chirp in the recording. This includes any silence before playback. |
| Common offset | A positive value means the received tones shifted higher in frequency. |
| Clock | A positive ppm value means the received tone spacing widened. A 30 ppm shift at 3,000 Hz contributes +0.09 Hz. |
| Peak and rail hits | Computed from the input PCM between the outer marker edges. Reduce gain if either rail was reached or less than 6 dB of peak headroom remains. |
| RMS | Level during the central 3.6 seconds. Below −40 dBFS, check receive gain. |
| Midband gain | Median tone gain from 900 through 2,400 Hz relative to the generated WAV, including the entire playback and receive chain. |
| Response and ripple | The 28 gain values use that median as zero. Ripple is maximum minus minimum across 300–3,000 Hz. More than 6 dB suggests checking filters and repeating on a steady path. |
| Tracked tones | Number supporting the joint offset and clock estimate. Fewer than 24 triggers a warning. |
| Tones over residual | Power in the fitted tones relative to the remaining energy over 250–3,050 Hz. Below 25 dB, inspect the fit and repeat. Values at or above 90 dB report as 90. |

The warnings are diagnostic heuristics. A data waveform may have higher
peaks. A clean calibration cannot establish packet success, RF bandwidth
or compliance. The residual includes drift and fading. Distortion products
coincident with tones can disappear into the fitted gains. Treat this
ratio separately from the [channel model’s nominal 2,500 Hz SNR](HF_CHANNEL.md).

## Measurement model

Rising and falling 250 ms chirps bracket four seconds of simultaneous
tones at 100 Hz spacing. Quadratic starting phases limit the peak amplitude.
The analyzer searches the entire recording for a matched pair. Opposite
timing shifts provide a coarse frequency estimate. Phase slopes from 40 ms
blocks then fit a common offset plus a frequency-dependent clock error.

```text
measured Hz = carrier_hz + nominal Hz × (1 + clock_ppm / 1,000,000)
```

The response is measured at those corrected frequencies. The original WAV
and equipment settings remain untouched. The fit requires at least eight
usable tones spanning 900 Hz and rejects estimates beyond ±45 Hz or ±500 ppm.
Acquisition can fail earlier in noisy or rapidly changing conditions.
Repeat on a stable wired path before attributing a slope to an oscillator.
Multipath and Doppler can bias the inferred clock by several ppm.

Run `python -m pytest -q tests/test_hfbench_calibration.py` to check timing,
clock error, frequency offsets, level changes, filtering, stereo selection,
clipping and rejection of incomplete or unrelated audio using synthetic WAVs.
