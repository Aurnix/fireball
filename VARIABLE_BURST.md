# Variable-length data bursts

A Direct packet can shorten its final data slot to 4–19 blocks. Each block lasts 50 ms. The first slots still use 19 blocks, so the message limit and the number of slots stay the same. Full slots remain the default. This experiment applies to Direct packet loopbacks. Connected ARQ and its retransmission geometry are unchanged.

## Run it

Use an installed Fireball checkout as described in [Direct packet](DIRECT_PACKET.md). Compare a raw packet against the same bytes with full slots by running the first command again without `--variable-burst`.

```sh
python -m hf_ai_modem.cli loopback --packet --variable-burst --no-l4 --snr 20 --fixed-mcs 10 --payload-bytes 190 --json
python benchmarks/bench_variable.py --json
python benchmarks/bench_variable.py --case 20:10:190 --case 10:6:190 --seed 0 --repeat 20
python benchmarks/bench_variable.py --case 20:10:190 --channel good --retry-mcs 6 --seed 0 --repeat 5
python -m pytest tests/test_variable_phy.py tests/test_variable_link.py tests/test_variable_cli.py
```

The Python API uses `DaemonConfig(packet_mode=True, variable_burst=True, use_l4=False)` at the sender. Updated Direct receivers accept both lengths. Skywave exposes the paired test in **Dispatch → Fireball → Direct packet → Variable burst → Compare with Full slots**.

## Measured airtime

Raw binary messages, 48 kHz passband software loopback, 2.4 kHz, AWGN seed 42. Each pair used identical bytes, token, channel seed and modulation. The receiver verified delivery and returned a matching receipt on the first attempt. Times include the header, guard, data, receipt and modeled turnaround.

| Bytes | SNR | MCS | Full → variable blocks | Full → variable seconds | Net bps |
|---:|---:|---:|---:|---:|---:|
| 190 | +5 dB | 4 | 19 → 16 | 2.288 → 2.138 | 664 → 711 |
| 190 | +10 dB | 6 | 19 → 9 | 2.288 → 1.788 | 664 → 850 |
| 190 | +15 dB | 7 | 19 → 8 | 2.288 → 1.738 | 664 → 874 |
| 190 | +20 dB | 10 | 19 → 4 | 2.288 → 1.538 | 664 → 988 |
| 938 | +10 dB | 6 | 57 → 43 | 4.188 → 3.488 | 1,792 → 2,151 |
| 938 | +20 dB | 10 | 19 → 19 | 2.288 → 2.288 | 3,279 → 3,279 |
| 988 | +20 dB | 10 | 38 → 23 | 3.238 → 2.488 | 2,441 → 3,176 |
| 4,935 | +20 dB | 10 | 95 → 95 | 6.088 → 6.088 | 6,485 → 6,485 |

At +20 dB a 190-byte packet used 308 ms of data waveform, down from 1,058 ms. Total airtime fell 32.8%. The 680 ms of control and guard time and 550 ms turnaround still apply. The result is sensitive to packet length. At MCS 10, block 18 fits 935 bytes. A 938-byte message needs the entire slot. At 988 bytes, a second slot is required and can shrink to four blocks.

For 190 bytes, all 20 seeds at each of +10 and +20 dB passed in both modes on the first attempt. With Good Watterson fading at +20 dB and seeds 0–4, each mode needed a retry from MCS 10 to MCS 6 in all five cases. Full slots used 4.002 simulated seconds across those attempts and variable bursts used 2.752 seconds. Silent timeout waits and local processing appear only in benchmark wall time. No radio hardware was tested.

## Wire format and recovery

- Each slot gets its own rate-matched LDPC codeword, preserving the selected modulation and coding rate. The final slot uses the smallest permitted block count that fits the remaining payload and ten bytes of metadata, length and CRC. Four blocks retain the receiver's channel smoothing and clock drift estimation. No coded waveform is truncated.
- At full length, the original type 10 request is used. For a short last slot, types 12 through 19 encode MCS 3 through 10 as `type = 9 + mcs`. The former capability byte holds the total data block count. Divide by 19 to find full slots and the final remainder. The short form requires a remainder from 4 to 18 and at most five slots. Invalid and alternate full-slot encodings are rejected.
- The scrambler is bound to the entire request, including the length. Blocks interleave round-robin across slots, skipping the last codeword once it runs out. The receiver arms its data detector for the announced length, restores the codeword order, and verifies all slot CRCs before delivery.
- Lower-rate retries recalculate the slot count and block count. The final retry, when retries are allowed, uses full slots so a receiver that only understands original Direct packets can respond. A one-attempt test sends the requested length. Receipts for any actually transmitted attempt may confirm the message. A source and token with identical bytes is delivered once within the Direct duplicate cache window.
- The JSON field `packet_block_history` contains the total data blocks sent in each attempt. `packet_full_blocks` counts their full-slot equivalents. `packet_saved_s` measures the data time removed at that same attempt count. The paired benchmark's `air_saved_pct` compares actual complete exchanges, which can have different retry counts.
