# Compact receipts and the one-second target

A Direct sender using [combined bursts](COMBINED_BURST.md) can request a single 150 ms receipt. The ordinary reply lasts 300 ms. The default modeled radio turnaround remains 550 ms. A 190-byte payload at MCS 10 with the compact reply takes **1.117 seconds** at that default. With 350 ms of modeled turnaround the same exchange takes **0.917 seconds**.

## Reproduce it offline

Use the environment in [Direct packet](DIRECT_PACKET.md). These two comparisons vary the receipt at fixed turnaround. The third command emits the full counters for a single compact trial.

```sh
python benchmarks/bench_combined.py --compare-receipts --case 20:10:190
python benchmarks/bench_combined.py --compare-receipts --turnaround-ms 350 --case 20:10:190
python -m hf_ai_modem.cli loopback --packet --variable-burst --combined-burst --compact-receipt --turnaround-ms 350 --no-l4 --snr 20 --fixed-mcs 10 --payload-bytes 190 --json
python -m pytest tests/test_compact_phy.py tests/test_compact_link.py
```

In Skywave open **Fireball → Try 1 second → Compare with Combined**. The simulated 64-byte WX2 and 190-byte test payload both fit in the minimum four data blocks at MCS 10.

## Timing

The four-block waveform contains 308.33 ms of data and shared synchronization, plus 108.33 ms of embedded header time. Add 150 ms for the compact reply. That leaves **less than 433.333… ms** of total switching time to finish under one second. The largest whole millisecond setting is 433. At MCS 10 up to 200 bytes fit in four blocks. A fifth block costs another 50 ms.

`--turnaround-ms` accepts 0–5000 whole milliseconds on Direct loopbacks. It models the **total** radio switching budget for one request and one reply. Each transmission consumes half the configured time. A lost reply still counts if the peer transmitted it. A reply that was never sent costs nothing. The setting changes simulated accounting only. It leaves PTT, audio lead and tail, and receipt timeouts alone. The example 350 ms is hypothetical. Hardware latency and over-the-air performance have not been measured.

The table uses seed 42, 48 kHz simulated passband audio, 2.4 kHz, AWGN, raw bytes and one verified attempt per run. Rates include the entire modeled exchange. The first two columns of rates isolate the new waveform. The last column also changes modeled switching time.

| Bytes | SNR | MCS | Standard reply, 550 ms | Compact, 550 ms | Compact, 350 ms |
|---:|---:|---:|---:|---:|---:|
| 190 | +10 dB | 6 | 1,002 bps | 1,112 bps | 1,303 bps |
| 190 | +20 dB | 10 | 1,200 bps | 1,361 bps | 1,658 bps |
| 938 | +20 dB | 10 | 3,721 bps | 4,020 bps | 4,502 bps |
| 4,935 | +20 dB | 10 | 6,787 bps | 6,967 bps | 7,222 bps |

## Receipt format and recovery

The Python sender uses `DaemonConfig(packet_mode=True, variable_burst=True, combined_burst=True, compact_receipt=True, use_l4=False, turnaround_s=0.350)`. The receiving Direct station reads the mode from the request. Each geometry uses at most seven bits. Bit 7 of the signed geometry byte requests a compact reply and participates in both the request CRC and the slot whitening seed. Unflagged requests keep their existing representation.

The receiver sends a 16-bit packet token and the complete 32-bit delivery CRC over the packed request and reconstructed bytes. Both callsigns, geometry and requested reply type are covered. CRC16 protects the six-byte reply body. LDPC maps the resulting 64 bits into 168 bits carried in 84 π/4-QPSK symbols. Two 48-symbol preamble halves distinguish this profile. The complete waveform occupies 1,440 samples at 9,600 Hz. Checksums detect errors and correlate replies. They do not authenticate a station.

The sender accepts only the reply format, token and checksum expected for a request it actually sent. On the final retry it uses the original full-slot request and 300 ms receipt for compatibility. A matching delayed reply to an earlier attempt remains valid. Repeated deliveries are suppressed. The JSON fields `packet_compact_receipts`, `packet_receipt_saved_s` and `packet_compact_acked` distinguish the actual transmitted replies, their savings and the reply accepted by the sender. Use total simulated seconds to compare different retry histories. Wall time includes CPU work and timeout waits.

With 350 ms modeled turnaround, both receipt formats delivered 190 bytes on the first attempt across seeds 0–19 at +10 and +20 dB, and 120 bytes across seeds 0–9 at +3 dB. Good Watterson fading at +20 dB needed an MCS 10 to MCS 6 retry in four of five seeds and the third full fallback on seed 4 in both formats. In that final case no compact receipt was transmitted and there was no receipt saving.
