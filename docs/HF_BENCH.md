# Fireball HF bench

Use this lab to measure the rate a sender can **confirm**, recover a file from independent recordings, and measure a sound path before a radio trial. The [test results](HF_RESULTS.md) include failures. The experiment uses a new waveform and packet format alongside Fireball Network and Direct. It does not change the installed station protocol, deliver mail, detect a clear channel, identify an amateur station, key a radio or play sound.

## Quick start

Install the checkout in a virtual environment with Python 3.11 or later. The bench uses NumPy and SciPy. It needs no L4 weights or accounts. The `fireball-hfbench` command is an alias for `python -m hf_ai_modem.hfbench` after installation.

```sh
python -m pip install -e .
python -m hf_ai_modem.hfbench trial --mode sc256 --channel skywave --snr 32
python -m hf_ai_modem.hfbench trial --mode ofdm256 --channel drift --snr 28 --frames 60 --window 12 --retries 2
```

Choose the same waveform at both ends. Start with `sc64` on an unfamiliar audio path. For high throughput try `sc256` on a fading path and `ofdm256` on a clean or dominant path. Compare both before choosing. The signal level is the average **before fading**, referenced to noise in 2,500 Hz. See [channel settings](HF_CHANNEL.md) for the assumptions behind each profile.

| Mode | Net bytes per test frame | Frame duration | Maximum bytes in a single file WAV |
| --- | ---: | ---: | ---: |
| `ofdm256` | 1,925 | 1.26958 s | 123,172 |
| `ofdm64` | 1,439 | 1.26958 s | 92,068 |
| `sc256` | 1,731 | 1.15000 s | 110,756 |
| `sc64` | 1,181 | 1.15000 s | 75,556 |

Each physical frame includes its own synchronization, training, error correction and CRC. A single-WAV file uses another 28 bytes per **file**. A long transfer uses 26 bytes per **frame** to let the sender repack holes from earlier windows. The last frame is padded. Use the true file size to measure a file.

## First audio test

1. Generate the [calibration WAV](HF_CALIBRATION.md). Check it locally, then through a wired audio loopback with transmission disabled. Check which stereo input has the best signal. Look for clipping, mistuning, an unexpectedly narrow filter and gain changes. Repeat the calibration after changing equipment.
2. Use synthetic data and a fresh seed. Start with a few frames for a clean file test. The generating and receiving commands can run on different computers. At the receiving end, supply only the WAV and the waveform. Never feed the receiver the original data, seed, timing, SNR or oscillator settings.
3. Process a recording of the return waveform at the original sender. Compare the confirmed count and content ID. Save captures before changing levels. The optional [input-only recorder](HF_RECORD.md) requires explicit device selection and confirmation.

```sh
python -m hf_ai_modem.hfbench generate --mode sc64 --frames 4 --seed 611 --output tx.wav
python -m hf_ai_modem.hfbench analyze --mode sc64 --input tx.wav --reply-output ack.wav
python -m hf_ai_modem.hfbench receipt --mode sc64 --frames 4 --seed 611 --input ack.wav --retry-output gaps.wav
```

Replace `tx.wav` and `ack.wav` on the input side with separately recorded audio to exercise the interfaces. Clean playback of a reference file is useful for debugging. Only an independently measured path can establish radio performance. The sender must be able to receive a BPSK OFDM reply even when testing single-carrier data.

The receiver accepts 1–120 seconds of PCM16 WAV, mono or stereo, sampled at 44.1 or 48 kHz, up to 16 MiB per file. Stereo is inspected channel by channel. Use 48 kHz mono for long captures. A 64-frame stereo WAV plus extra silence can exceed the size limit. Output files are created exclusively. Choose fresh names for each run.

For faster turnaround, use the [streaming listener](HF_LISTEN.md). It decodes one burst as samples arrive and can save a receipt before a recording ends. It accepts raw PCM from a pipe or an explicitly selected, confirmed input. Review the result before playing any reply externally. The listener never plays audio or keys a transmitter.

### Impulsive noise

For OFDM256, try [impulse repair](HF_IMPULSE.md) on a damaged capture. Add `--impulse-repair` to `analyze`, `listen`, `trial` or `endurance`. It acts only at the receiver. A second decode can recover a frame after a failed CRC. The extra processing can reduce timing margin. The count `impulse_repaired_frames` includes successful second decodes of repeated copies. Capture and listener counts cover the current recording only. To simulate noise, set `--impulses-per-s` independently.

## Carry a real test file

**Use only non-private test bytes.** The signal is unencrypted and anyone with the recording can recover it. The protocol omits the original filename. An incoming file is untrusted. Saving is explicit and the CLI refuses overwrites. Use a fresh seed for each experiment. The receipt checks a content identifier and cannot establish origin or freshness.

```sh
python -m hf_ai_modem.hfbench generate --mode ofdm256 --seed 730 --payload test.csv.gz --output data.wav
python -m hf_ai_modem.hfbench analyze --mode ofdm256 --input data.wav --file-output recovered.bin --reply-output reply.wav
python -m hf_ai_modem.hfbench receipt --mode ofdm256 --seed 730 --payload test.csv.gz --input reply.wav --retry-output missing.wav
```

The sender uses the original bytes and seed to check the reply. If all data arrived, it generates no retry. On a partial record the analyzer can generate a reply but will withhold the file. If the sender received no matching receipt, it has no verified bitmap. Repeat the return leg or the reference burst. Never infer success from a silent recording.

When a partial reply names gaps, give the receiver the recording of the shorter retry and the earlier recording together. Use a new file path for the final receipt.

```sh
python -m hf_ai_modem.hfbench analyze --mode ofdm256 --input missing.wav --earlier data.wav --file-output restored.bin --reply-output final.wav
python -m hf_ai_modem.hfbench receipt --mode ofdm256 --seed 730 --payload test.csv.gz --input final.wav
```

Use `--earlier` up to seven times in the CLI. Each recording must contain exactly one matching transfer. Conflicting bytes or a failed whole-transfer digest prevent a valid reply. For a known local source, compare the recovered bytes directly, for example with `python -c "from pathlib import Path as P; assert P('test.csv.gz').read_bytes()==P('restored.bin').read_bytes()"`. No compression or automatic unpacking occurs. A compressed file and arbitrary bytes of equal length consume the same number of frames. Noise can produce different retransmissions.

## Sustained transfers

```sh
python -m hf_ai_modem.hfbench endurance --mode ofdm256 --channel skywave --snr 32 --seed 42 --kib 1024
python -m hf_ai_modem.hfbench endurance --mode sc256 --channel skywave --snr 32 --seed 42 --kib 1024 --realtime
python -m hf_ai_modem.hfbench endurance --mode ofdm256 --channel skywave --snr 30 --seed 42002 --min-retry-s 8
python -m hf_ai_modem.hfbench endurance --mode ofdm256 --channel skywave --snr 32 --seed 42 --window 24 --min-retry-s 8 --impulses-per-s 2 --impulse-repair --realtime --progress
```

`endurance` accepts 1–1,024 KiB of deterministic random bytes or `--payload PATH` with 1 byte to 1 MiB. It sends fresh data first and repacks outstanding pieces in later passes. The default is 12 frames per window and up to three additional attempts. Each batch has at most 64 positions for a cumulative receipt. Every leg uses the same evolving channel and clock. `--min-retry-s` charges only the extra idle time needed to space copies of each missing piece. No propagation information is available to the scheduler.

The streaming test accepts 1–24 frames per turn. A full 12-frame OFDM turn occupies 15.335 s with guards. A 24-frame turn occupies 30.570 s. SC256 takes 13.9 and 27.7 s respectively. Longer bursts can improve sustained throughput, at the cost of a longer uninterrupted transmission and later feedback. The batch `trial` limit remains 12.

With `--progress`, the CLI emits one JSON line on standard error after each turn. Each provisional row counts the unique original bytes acknowledged so far, repair pass, attempts, retries and scheduled seconds. A reply can confirm earlier attempts. Padded bytes are excluded. An early stop leaves a partial trace. Only the final standard output includes the whole-file integrity check, completion and wall measurement. With `--json` the two streams stay separate.

The incremental listener consumes 20 ms PCM blocks. It keeps recent samples across block boundaries and searches for partial preambles. A valid frame header gives the apparent end of the entire window, even when its last frame is missing. A recording ending cannot trigger a reply. A 150 ms extension of noisy receiver audio permits the listener to keep listening after the data leg. Without a decoded header the exchange times out.

`--realtime` paces the same simulated audio against the host's monotonic clock. A 1 MiB test may run for 13 minutes or longer. It never opens an audio device. The sender waits for the actual reply duration and preserves the second half of the switch even after a late start. An expired reply receives no credit. Channel samples are generated on the scheduled link timeline. Host generation time and operating-system delays are charged to the wall measurement. This exercises a streaming decoder on one host. Radio buffering, PTT, oscillator behavior and human handling still need to be measured separately.

## Interpret the numbers

* `goodput_bps` is eight times unique confirmed bytes divided by the complete scheduled exchange. It includes guards, forward frames, actual receipts, both radio switches, retries, missing-reply slots, timeout margins and any repair pause. Partially transferred files can have a high rate. Check `complete` and both file digests. `completed_bps` gives zero for an incomplete transfer.
* `serial_bps` adds the entire simulator's work time to airtime, including propagation and DSP, excluding explicit pacing sleeps. `adjusted_bps` adds measured excess reply preparation time instead. Neither predicts a particular sound card.
* `wall_bps` exists only in paced endurance runs. It includes building the waveforms, simulating the path, waiting, decoding both directions, retransmitting and verifying the data. It excludes Python startup and generating the initial random data.
* `trial` decodes whole windows in batches for reproducible comparisons. It reports the worst receive-and-reply work against half the turnaround. A late batch reply still counts under the scheduled model. `endurance` decodes incrementally and tracks the remaining work at the end of the burst. Check late and expired counts before claiming timing margin.
* A successful command means the measurement ran. Check the JSON `complete` field to decide whether to accept the transfer. With `--json`, WAV outputs without a path use base64. Received file bytes require `analyze --include-file --json` or `--file-output new.bin`. Keep JSON containing audio or file bytes private.

## Radio trial log

For each direction record the equipment, audio passband, sample rate, channel, level controls, mode, test ID and file size. Keep microphone processing, noise suppression, gating and automatic leveling out of a transparent audio path where possible. Confirm both sides can pass 300–3,000 Hz. Record noise and signal separately and state the SNR reference. Compare the original and received spectra and monitor actual RF bandwidth separately from software audio width.

Start with a cabled, transmit-disabled audio loopback. Use the equipment manuals and a suitable controlled test setup for any later RF work. The operator is responsible for frequency selection, station identification, authorization and equipment limits. These experimental frames have no callsign or automatic radio controls. The long simulations do not prescribe transmitter duty cycle.

For a timed file trial, start just before external playback and stop after a matching complete receipt has been decoded at the original sender. Include operator delays and all repeat attempts. WAVs have 0.5 s of quiet at **each edge** of each recording, compared with 50 ms per edge in the scheduled model. Eight-frame WAV tests are too short for the 10 kbps target even with almost instant turnaround. Use 24–64 frames with nearly full payloads for a throughput check. Disclose the path, any failures, individual elapsed times and the confirmed unique file bytes. [Skywave](https://github.com/Aurnix/hf-signal-lab) also provides a manual timer and a WAV workflow.

See [on-air test format](HF_FORMAT.md), [single-carrier details](HF_SCFDE.md), [channel reference](HF_CHANNEL.md) and [measured results](HF_RESULTS.md).
