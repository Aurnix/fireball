# Fireball Wideband

Wideband is an experimental, one-way CP-OFDM packet modem for **offline**
VHF/UHF channel simulations. The transmitter generates complex IQ, and the
receiver reconstructs bytes from IQ and a tuned sample-rate profile. It has
no hardware, networking or PTT interface. Its packet format is independent
of Fireball's HF Direct and connected modes.

## Reproduce a benchmark

From a Python environment with Fireball installed, run

```sh
python -I -m hf_ai_modem.wideband --profile all --snr 10,20,30 --seed 42 --payload-bytes 8192
python -I -m hf_ai_modem.wideband --profile 25k,1m --channel multipath --cfo-hz 275 --snr 0:30:5 --json
python -I -m hf_ai_modem.wideband --profile 2m --snr 30 --mode 64qam --file payload.bin --json
```

An uninstalled checkout can instead use `python -m hf_ai_modem.wideband`
with its `src` directory on `PYTHONPATH`. Python isolated mode ignores
that environment variable.

* The generator uses PCG64 with the supplied unsigned 32-bit seed. File
  input preserves the bytes exactly. The payload limit is 1–65,536 bytes.
* SNR accepts a list or an inclusive ascending integer range in dB.
  Each invocation permits at most 48 profile and SNR pairs. Each pair gets
  one packet. A single trial does not establish a packet error rate.
* `--mode` accepts `qpsk`, `16qam`, `64qam` or `auto`. Automatic selection
  uses the **requested** channel conditions before transmission. In AWGN
  it selects 16-QAM from 15 dB and 64-QAM from 22 dB. In multipath it
  uses 16 and 24 dB respectively. Below those thresholds it uses QPSK.
  This is a simulation policy with known conditions. There is no adaptive
  rate negotiation between stations.

The JSON schema is `fireball.wideband.v1`. The top level includes the seed,
payload length, payload CRC32 and rows. Each row reports physical settings,
sample counts, verified rates, estimated carrier offset, and stage outcomes
(`sync_ok`, `header_ok`, `crc_ok`, `verified`). A failed trial includes an
`error` and zero useful throughput. A completed sweep can include failures.
Malformed requests return exit code 2 and an error object in JSON mode.

## Profiles and an example

All profiles use the same 256-point FFT and a 16-sample cyclic prefix. The
table gives nominal active-tone bandwidth, complex sample rate, subcarrier
spacing, duration including prefix, and the verified one-way rate for the
8,192-byte seed-42 AWGN example at +30 dB.

| Profile | Active width | Samples/s | Tone spacing | Symbol time | Verified bit/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 25k | 25 kHz | 32,000 | 125 Hz | 8,500 µs | 104,191 |
| 100k | 100 kHz | 128,000 | 500 Hz | 2,125 µs | 416,763 |
| 250k | 250 kHz | 320,000 | 1,250 Hz | 850 µs | 1,041,908 |
| 500k | 500 kHz | 640,000 | 2,500 Hz | 425 µs | 2,083,816 |
| 1m | 1 MHz | 1,280,000 | 5,000 Hz | 212.5 µs | 4,167,631 |
| 2m | 2 MHz | 2,560,000 | 10,000 Hz | 106.25 µs | 8,335,262 |

For the 2 MHz example, 20,128 samples at 2.56 MS/s take 7.8625 ms. The
receiver verified 65,536 payload bits, equivalent to 1,041,908 bytes/s.
The result includes all training, header, pilots, cyclic prefixes, FEC,
checksums and final symbol padding. It excludes reverse traffic, hardware
turnaround, retransmissions, CPU processing and scheduling. It does not
measure real-time processing capacity or sustained application goodput.

## Packet and receiver

1. One training symbol repeats every 32 samples. Two identical broadband
   training symbols follow. The receiver correlates the repetitions,
   corrects coarse carrier offset and matches the broadband reference
   to find the FFT boundary. The two broadband symbols refine frequency
   and provide a least-squares estimate of a 16-tap channel.
2. A BPSK header carries magic `W1`, one byte each for profile and mode,
   a big-endian 32-bit payload length and a CRC16-CCITT initialized to
   `0xffff`. Profile indices follow the table. Mode indices follow the
   modulation order below. Header coding always uses rate 1/2.
3. The payload has a CRC32 over the protected header and payload. A
   constraint-length-7 convolutional code with octal generators 171 and
   133 protects strips of at most 480 bits. Each strip terminates with
   six zero inputs. Puncturing yields nominal rates of 1/2 for QPSK,
   3/4 for 16-QAM and 5/6 for 64-QAM. A deterministic permutation spreads
   coded bits across tones and symbols. Whitening includes padding to
   avoid peaks caused by repeated values.
4. Tones ±1 through ±100 carry symbols. Eight pilots at ±12, ±37, ±62 and
   ±87 track common phase on every header and payload symbol. The receiver
   equalizes the remaining 192 tones, forms soft Gray-QAM bit observations
   weighted by channel gain, inverts the permutation and applies Viterbi
   decoding. The header selects the modulation and length at the receiver.
5. The receiver releases bytes only on a valid payload CRC. The benchmark
   separately verifies byte-for-byte equality with the input.

## Channel and accounting

The channel varies arrival time and initial phase with an independent
seeded generator. It adds a configurable carrier offset and complex
Gaussian noise. SNR uses average active packet power after the channel
and noise power in the nominal active width. Noise variance across all
complex samples is signal power × sample rate / active width ×
`10**(-snr_db/10)`. The multipath option adds two static echoes at delays
of 3 and 8 samples with complex gains `0.35 exp(0.5j)` and `0.20 exp(-1j)`.
Their delays in seconds therefore depend on the sample rate. The model
omits Doppler spread, clock drift, nonlinear amplifiers and RF filtering.

The coarse carrier estimate is unambiguous within approximately ±sample
rate / 64. Detection searches the first six symbol durations. Large
offsets or late packets can fail synchronization. The same random seed
reuses normalized noise across comparable cases to support paired trials.

* `occupied_hz` is the nominal active-tone bandwidth. `occupied_99_hz` is
  a separate estimate of symmetric 99% power width using the first 16,384
  samples and zero-padding for shorter packets. The rectangular OFDM
  pulses have sidelobes. `papr_db` uses the generated complex samples.
* `gross_bps` equals active width × payload bits per constellation point.
  `overhead_pct` measures the fraction consumed by packet structure and
  coding relative to that reference. It excludes guard spectrum and
  remains defined for failed packets.
* `seconds` equals the emitted IQ sample count divided by sample rate.
  `net_bps` equals verified payload bits divided by seconds.
  `bytes_per_second` equals `net_bps / 8`.

## Fireball Network bridge

```python
from hf_ai_modem.wideband import loopback

received, stats = loopback(b"Weather report", "W1AW", "K6PGV", profile="1m", snr_db=20)
assert received == b"Weather report"
```

Pass `transport=loopback` to `network.exchange.sync` for two local Network
stores. The callsigns identify the simulated link endpoints. Routing,
address checks and destination receipts belong to Network. Each receipt
uses a separate reverse packet. Each transport call accepts one nonempty
wire message of at most 65,536 bytes and raises on failed verification.
Larger messages require an alternate transport.

The CLI option `--stdin` consumes binary input and takes one profile and
one SNR, defaulting to 1 MHz at +20 dB. Optional `--sender` and `--peer`
set the station names. Successful output is JSON with `stats` and
`received`, the base64-encoded bytes recovered by the receiver. On a
failure it returns exit code 2 with no recovered payload.
