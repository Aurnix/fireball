# Direct packet

Direct transfers one raw message in a single addressed transmission followed by a checked receipt. The connected modem remains the default for sessions, rate negotiation, semantic compression, selective retransmissions and long messages. Direct requires two packet-capable stations and a chosen data rate. The CLI exposes this experiment only in offline loopback.

## Try it

Use Python 3.12 and a fresh virtual environment in the checkout. Raw packet trials do not need the language model.

```sh
python -m pip install -e ".[dev,codec]"
python -m hf_ai_modem.cli loopback --packet --no-l4 --snr 20 --fixed-mcs 10 --payload-bytes 938 --json
python -m hf_ai_modem.cli loopback --packet --no-l4 --snr 20 --fixed-mcs 10 --retry-mcs 6 --channel good --payload-bytes 938 --seed 2 --json
python benchmarks/bench_packet.py
python benchmarks/bench_packet_fading.py --seeds 5
python -m pytest tests/test_packet_phy.py tests/test_packet_link.py tests/test_packet_cli.py
```

Use `--payload-file forecast.wx2` instead of `--payload-bytes` for an existing file. Packet mode requires 2.4 kHz, raw bytes and a fixed MCS from 3 to 10. The sender chooses the smallest whole number of slots regardless of `--burst`. Oversized messages fail before transmission. If you specify a lower retry rate, the entire message must also fit at that rate.

| MCS | Bytes per slot | Maximum message in five slots |
|---:|---:|---:|
| 3 | 149 | 745 |
| 4 | 229 | 1,145 |
| 5 | 319 | 1,595 |
| 6 | 420 | 2,100 |
| 7 | 532 | 2,660 |
| 8 | 738 | 3,690 |
| 9 | 851 | 4,255 |
| 10 | 987 | 4,935 |

Skywave's updated **Dispatch → Fireball → Direct packet → Compare with Fast connected** pins one WX2 file. Both trials share the SNR, raw bytes, fixed data rate and slot count. Skywave limits its inputs to 4,096 bytes and uses AWGN. The optional fallback-rate experiment is available in the Fireball CLI.

## Timing and results

These measurements use full slots. The optional [variable burst](VARIABLE_BURST.md) extension sizes the last slot to its payload and preserves the full-slot limits above.

The table uses 938 seeded random bytes, 48 kHz simulated passband audio, AWGN and seed 42. The baseline already uses the fast controls from commit `e04a7c3`. Each pair used the minimum slots for that MCS. All paired transfers passed the byte comparison on the first attempt.

| SNR | MCS | Slots | Fast connected | Direct | Rate change |
|---|---:|---:|---:|---:|---:|
| +5 dB | 4 | 5 | 9.35 s | 6.09 s | 802 → 1,233 bps |
| +10 dB | 6 | 3 | 7.45 s | 4.19 s | 1,007 → 1,792 bps |
| +15 dB | 7 | 2 | 6.50 s | 3.24 s | 1,154 → 2,317 bps |
| +20 dB | 9 | 2 | 6.50 s | 3.24 s | 1,154 → 2,317 bps |
| +20 dB | 10 | 1 | 5.55 s | 2.29 s | 1,351 → 3,279 bps |

A successful first attempt replaces 2.845 s of connected control frames with a 300 ms address header, 80 ms guard and 300 ms receipt. Three 550 ms round trips become one. Together those changes save **3.265 seconds**. At MCS 10 the 1.058 s data burst stays the same. The non-data share falls from 80.9% to 53.8%. At MCS 6 with three slots it falls from 60.3% to 29.4%. A full 4,935-byte direct packet measured 6,485 bps over 6.09 seconds in a separate +20 dB MCS 10 loopback.

The CLI counts actual transmitted receipts from the peer, including replies missed by the sender. Its simulated airtime includes the waveform, guard and modeled turnaround. It excludes silence during timeouts and local CPU work. Benchmark wall seconds include both processing and waits. The simulation runs without real-time audio pacing. These measurements do not predict the elapsed time on a particular radio.

### What fading changed

At +20 dB, MCS 10 succeeded on the first attempt for all 20 AWGN seeds 0–19. The modem's synthetic Good Watterson profile gave very different results for 938 bytes across seeds 0–4, with three attempts allowed.

| Policy | Confirmed |
|---|---:|
| Fixed MCS 10 | 0/5 |
| MCS 10, then MCS 6 on a missing receipt | 4/5 |
| Fixed MCS 6 | 5/5 |

This small experiment illustrates why SNR alone cannot select a reliable mode. In uncertain propagation, consider using a lower rate from the start or a negotiated connected session. No hardware or over-the-air link was tested.

## Protocol notes

1. A 16-byte PACKET_REQ (type 10) uses the fast control waveform. Its fields are type, token high byte, two packed six-byte callsigns, one byte encoding `((slots - 1) << 4) | mcs`, then token low byte. A short guard allows the receiver to arm its data detector before the preamble. Both parts share one PTT interval.
2. Each data slot carries the 16-bit token, zero-based slot index and slot count in its four-byte header. Data uses the standard interleaver and LDPC RV0 with CRC32 per slot. The whitening mask uses NumPy PCG64 initialized from the CRC32 of the packed request, generating uint8 bits in slot-major order. Both callsigns, token and geometry therefore affect decoding.
3. A receiver accepts only a complete addressed message. Its PACKET_ACK (type 11) uses a 16-byte big-endian record containing type, token high byte, full token, CRC32 of the packed request followed by the complete payload, two reserved zero bytes and the receipt source callsign. CRC checks detect transmission errors. They do not authenticate the sender.
4. The sender accepts a receipt only for the expected peer, token and content of an attempted transmission. A missing or incorrect receipt causes a bounded whole-packet retry. With `--retry-mcs`, the second attempt changes rate and re-encodes the same bytes under the same token. A delayed valid first receipt can still confirm delivery. JSON includes the MCS path and, when a retry rate is configured, each attempt's slot count.
5. A 240-second in-memory cache tracks up to 512 source/token pairs and exact payloads. A duplicate gets another receipt without a second delivery. Conflicting bytes under a cached token are rejected. A full cache rejects new entries until expiry. Restarting the receiver clears this protection. A new explicit send uses another token, even for identical bytes.

An unconfirmed transfer can still have been delivered. The sender never automatically opens a connected session after an ambiguous timeout. The receipt confirms acceptance into the receive queue, not application processing or persistent storage.
