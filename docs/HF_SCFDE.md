# Single-carrier HF bench

These two experimental waveforms send uncompressed data through a nominal
2.7 kHz SSB audio passband. Choose the same mode at each end. The bench
modem runs independently of the regular Fireball Direct and connected
protocols. It does not control audio devices, a transmitter or PTT.

| Parameter | `sc256` | `sc64` |
| --- | ---: | ---: |
| Constellation | 256-QAM | 64-QAM |
| Transmitted coded bits per frame | 17,920 | 13,440 |
| LDPC information bits, including CRC | 14,000 | 9,600 |
| Bytes after the 4-byte PHY CRC | 1,746 | 1,196 |
| Bytes after the 15-byte bench header | 1,731 | 1,181 |
| Frame duration, including pulse tails | 1.150 s | 1.150 s |
| Bench payload rate within a frame | 12,042 bit/s | 8,216 bit/s |

The last row excludes guards, acknowledgments, radio turnaround and retries.
Only `sc256` has room to deliver 10 kbit/s. Choose `sc64` for a more forgiving
starting point on a channel with weaker signals or distortion.

## Repeat a test

From an installed Fireball checkout, run the following commands. All three
are offline. The waveform only exists as samples in memory or in a file.

```sh
python -m hf_ai_modem.hfbench trial --mode sc256 --channel drift --snr 30 --frames 24 --window 8 --turnaround-ms 550 --retries 1 --seed 42
python -m hf_ai_modem.hfbench generate --mode sc256 --frames 8 --seed 42 --output sc256-reference.wav
python -m hf_ai_modem.hfbench analyze --mode sc256 --input sc256-reference.wav
```

The eight-frame WAV contains 13,848 data bytes with 0.5 seconds of silence
on each side. The signal occupies 9.2 seconds of its 10.2-second duration.
Keep the original content ID. When analyzing a separate recording, check
that the ID, frame count and bytes recovered agree. The receiver searches
the recording without the generator's seed, signal start time, SNR, clock
offset or channel coefficients. The WAV test is one-way. Use `trial` for the
additional return-path timing and delivery checks.

* For a cabled recording, preserve audio from 300 to 3,000 Hz around a
  1,650 Hz center. A narrow voice filter, speech processing or audio clipping
  can erase points from the 256-QAM constellation. Check the recording
  for rail samples and usable input level. Zero samples at the digital
  rails cannot rule out earlier analog clipping or compression.
* The preamble search covers nine center frequencies from −80 to +80 Hz
  in 20 Hz steps. The two preamble halves refine the estimate within a
  search bin. A residual measured across the unique words tracks slower
  drift. The reported carrier offset includes any common channel phase
  slope, so a fading path can bias an oscillator measurement.
* EVM is the RMS error relative to a regenerated constellation after
  successful CRC verification. Missing EVM means there was no verified
  payload. EVM on a successful subset can look low during an outage,
  so always check the missing and repeated frames.
* The 99% audio power bandwidth comes from the PCM recording. RF occupied
  bandwidth and spectrum after a physical transmitter require separate
  measurement.

## Wire format and receiver

The transmit symbol rate is 2,400 baud, four samples per symbol at
9,600 samples/s complex. A root-raised-cosine pulse has rolloff 0.125
and a 40-symbol span. The pulse shaping, crest-factor limiter and
Gray QAM mapper use the existing Fireball primitives. The limiter
targets 7 dB complex-envelope PAPR. The real audio peak-to-RMS ratio
can be higher.

1. The PHY appends the big-endian IEEE CRC-32 of the ASCII bytes `FB27`,
   one octet containing the number of bits per QAM point, and the fixed
   payload. The domain prefix is implicit. It separates the two modes.
2. The existing Fireball QC-LDPC code encodes redundancy version 0.
   A deterministic bit permutation and whitening mask precede mapping.
   All payloads, including strings of zero bytes, take exactly one frame.
3. The preamble uses two identical 64-symbol PN-modulated Chu sequences.
   Ten 256-symbol blocks follow. Each contains a 32-symbol unique word
   (UW) and 224 payload points. A final UW closes the last block.
   Each UW is a 16-symbol Chu pilot extended cyclically by eight symbols
   on both sides. This gives 2,720 symbols plus the 40-symbol pulse span.
4. The receiver fits a regularized pulse-shaped response to 17 spectral
   samples from each of 11 pilots. Orthogonal polynomial trends estimate
   the temporal noise floor. Cubic interpolation supplies a varying
   transfer function over each block. Two iterations subtract estimated
   leakage due to the local slope and curvature of that response.
5. Frequency-domain MMSE filtering combines both sides of the pulse
   rolloff before symbol-rate sampling. This avoids fixing the sampling
   phase from a single preamble peak. The receiver demaps I and Q
   separately and runs up to 24 normalized min-sum iterations.
6. On a failed `sc256` decode the receiver estimates the available bits
   per symbol from the pilot response. If this reaches the required 6.25,
   it tries up to six iterations of LDPC-guided equalization. Each uses
   five parity-check iterations to estimate QAM means and variances.
   These soft estimates correct smooth errors in the pilot-derived
   channel across time and frequency. The previous equalizer observation
   is removed from the feedback to avoid counting it twice. A final
   LDPC pass allows 24 iterations. This step can be costly on marginal
   links. Check the measured response time against the turnaround budget.
7. After a remaining CRC failure with usable estimated signal, either mode
   can try a short-memory sequence estimate. It factors the regularized
   channel into a minimum-phase response and searches forward and
   backward between the known UW edges. Each direction keeps eight
   survivors, twelve symbols of memory and four QAM extensions per
   survivor. Agreement between the two directions controls the strength
   of interference cancellation. Another LDPC pass must still satisfy
   the frame CRC. A failed attempt returns no bytes.

Run `python -m pytest tests/test_hfbench_scfde.py` to check fixed bit
vectors, corruption, dropped tails, equal-strength echoes, LDPC feedback
in a selective fade and audio clock offsets. See [HF channel profiles](HF_CHANNEL.md) for the
difference between dominant-path and equal-power fading tests.
