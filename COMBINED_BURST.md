# Combined Direct bursts

The sender can carry the address, token and geometry in the first two blocks of the data waveform. This removes a separate fast header waveform and its 80 ms guard. The receiver still verifies the payload and returns the normal Direct receipt. Connected sessions, full slots and ordinary [variable bursts](VARIABLE_BURST.md) keep their existing formats.

## Try it

Use the environment in [Direct packet](DIRECT_PACKET.md). The CLI experiment runs in offline loopback with raw bytes, 2.4 kHz and fixed MCS 3–10. Remove `--combined-burst` to compare the same payload with a separate header.

```sh
python -m hf_ai_modem.cli loopback --packet --variable-burst --combined-burst --no-l4 --snr 20 --fixed-mcs 10 --payload-bytes 190 --json
python benchmarks/bench_combined.py --json
python benchmarks/bench_combined.py --case 20:10:190 --case 10:6:190 --seed 0 --repeat 20
python benchmarks/bench_combined.py --case 3:3:120 --seed 0 --repeat 10
python benchmarks/bench_combined.py --case 20:10:190 --channel good --retry-mcs 6 --seed 0 --repeat 5
python -m pytest tests/test_combined_phy.py tests/test_combined_detector.py tests/test_combined_cli.py tests/test_variable_link.py
```

In Skywave choose **Dispatch → Fireball → Direct packet → Combined burst → Compare with Variable**. The paired trial pins the same WX2 bytes and modulation for both runs. For a shorter reply, see [Compact receipts](COMPACT_RECEIPT.md).

## What changed on the wire

- The combined preamble uses two 72-symbol PN-Chu halves. Separate fast controls use 56 and ordinary data uses 64. Only Direct receivers enable the extra watcher. The sender opts in with `DaemonConfig(packet_mode=True, variable_burst=True, combined_burst=True, use_l4=False)`.
- The existing 16-byte request with CRC16 and LDPC protection occupies 336 coded bits. Two π/4-QPSK blocks carry those bits at 84 data symbols per block. One pulse-shaping filter spans the header and payload. Payload capacity and slot order are unchanged.
- The detector averages the three pilot measurements spanning the header. It checks the request, address and bounded geometry before extending the capture from the original preamble. It retains body samples that arrived in the same audio chunk. Full demodulation checks the header again and verifies every slot before delivery.
- A matching receipt covers the request and payload. Retries keep the token and may lower the MCS. With two or more allowed attempts, the last attempt uses the original separate header and full slots for older Direct receivers. A one-attempt trial uses only the selected format. The receiver suppresses repeated deliveries across formats.

## Measured results

Simulated 48 kHz passband audio, 2.4 kHz, raw bytes, AWGN seed 42. Each row compares variable data with a separate header against the same data with a combined header. Both modes confirmed every listed message on the first attempt.

| Bytes | SNR | MCS | Data blocks | Seconds, separate → combined | Delivered bps |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 190 | +5 dB | 4 | 16 | 2.138 → 1.867 | 711 → 814 |
| 190 | +10 dB | 6 | 9 | 1.788 → 1.517 | 850 → 1,002 |
| 190 | +15 dB | 7 | 8 | 1.738 → 1.467 | 874 → 1,036 |
| 190 | +20 dB | 10 | 4 | 1.538 → 1.267 | 988 → 1,200 |
| 938 | +10 dB | 6 | 43 | 3.488 → 3.217 | 2,151 → 2,333 |
| 938 | +20 dB | 10 | 19 | 2.288 → 2.017 | 3,279 → 3,721 |
| 988 | +20 dB | 10 | 23 | 2.488 → 2.217 | 3,176 → 3,566 |
| 4,935 | +20 dB | 10 | 95 | 6.088 → 5.817 | 6,485 → 6,787 |

The incremental header costs 208 symbols at 1,920 symbols/s, or 108.33 ms. This includes two blocks and the 16 extra preamble symbols. A combined attempt saves 2,608 baseband samples at 9,600 samples/s, or 271.67 ms. The remaining first-pass overhead totals 958.33 ms including the 300 ms receipt and 550 ms modeled turnaround. The usual data preamble and pilots remain in data time.

The CLI reports combined attempts and their header savings in `packet_combined_attempts` and `packet_header_saved_s`. The existing `packet_saved_s` measures only the shortened data slots. Both savings use the same attempt history. For an end-to-end comparison, use the measured difference in `seconds` between runs. This includes all transmitted replies and modeled turns. Silence waiting for a timeout and CPU processing appear only in local wall time.

## Reliability checks

Both formats delivered 190 bytes on the first attempt for seeds 0–19 at +10 and +20 dB. Both also delivered 120 bytes at +3 dB, MCS 3, for seeds 0–9. A damaged first receipt in each mode at +10 and +20 dB caused two transmissions and one application delivery.

Fading can reverse the gain. With Good Watterson fading at +20 dB, 190 bytes and MCS 10 falling back to MCS 6, the separate header needed two attempts on each of five seeds (2.752 s). Combined took two attempts on seeds 0–3 (2.208 s). Seed 4 needed the third full-slot attempt (3.922 s). This small simulated sample cannot predict hardware turnaround or over-the-air reliability.
