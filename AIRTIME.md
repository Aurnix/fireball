# Fireball airtime experiments

For single messages that fit one data window, see [Direct packet](DIRECT_PACKET.md) for a measured comparison with the fast connected mode below.

## Where the 7.21 kbps figure comes from

The +20 dB row in `bench_snr_sweep_2400.py` fixes MCS 10 at 2.4 kHz. Each trial fits 991 payload bytes into a PHY subframe. With all five trials passing on their first attempt, the calculation is 991 × 8 / (1.0270833 × 1.07) = **7,214 bps**. The 7% allowance is an assumption. No stations exchange control frames in this calculation.

The connected modem reserves another 4 bytes for a session header, leaving 987 bytes per MCS 10 slot. The adaptive path uses a 1 dB margin. With a +20 dB nominal channel it often starts at MCS 9, which carries 851 bytes. A 938-byte message then requires two slots. The last slot can contain padding. A five-slot window shares its preamble and may exceed the single-slot PHY reference during the data burst.

## Run locally

From the checkout, with Python 3.12 in a virtual environment, install the project and run the offline experiments. The raw trials do not require the optional L4 language model.

```sh
python -m pip install -e ".[dev,codec]"
python -m hf_ai_modem.cli loopback --snr 20 --burst 2 --no-l4 --fast-control --json --payload-bytes 938
python benchmarks/bench_reference.py
python benchmarks/bench_airtime.py --case 10:938:1 --case 10:938:3 --case 20:938:2 --case 20:4096:5 --case 20:24576:5 --jsonl results.jsonl
python benchmarks/bench_train.py --snr 20 --count 5 --size 938 --standard
python benchmarks/bench_train.py --snr 20 --count 5 --size 938
python -m pytest tests/test_fast_phy.py tests/test_fast_session.py tests/test_airtime_cli.py
```

For Skywave, set `HF_FIREBALL_PYTHON` to the absolute path of this environment's Python executable before launching Skywave. Use **Dispatch → Fireball → Compare controls**. Raw bytes skip the second compression pass on zlib-compressed WX2. A larger L4 frame can cost exactly the same airtime when the extra bytes still fit in the final slot.

## Measured full-session rates

These are byte-verified 48 kHz audio loopbacks at 2.4 kHz, seeded AWGN (42), adaptive modulation, L4 disabled, and a modeled 550 ms turnaround per round trip. All sessions completed with an acknowledged disconnect.

| SNR | Bytes | Slots per burst | Standard bps | Fast bps | Standard → fast seconds |
|---|---:|---:|---:|---:|---:|
| +10 | 938 | 1 | 430 | 801 | 17.44 → 9.37 |
| +10 | 938 | 3 | 585 | 1,007 | 12.83 → 7.45 |
| +20 | 938 | 2 | 632 | 1,154 | 11.88 → 6.50 |
| +20 | 4,096 | 5 | 2,224 | 3,503 | 14.73 → 9.35 |
| +20 | 24,576 | 5 | 3,932 | 5,188 | 50.00 → 37.90 |

For the +10 dB one-slot trial, the 17.44 s budget consists of 3.175 s of data, 11.515 s of controls and 2.750 s of turnaround. Six short controls save 8.07 s. The share spent away from data falls from 81.8% to 66.1%. Packing all three slots into one burst brings it to 60.3%. The prior release charged 1.470 s per received standard control. This version counts 1.645 s, matching the full transmitted waveform. Both columns above use the corrected accounting.

At +20 dB, pinning MCS 10 in the reference experiment delivers 24,675 bytes in five full windows at **6,133 bps** end to end. Sending five separate 938-byte packets with standard controls produced 554 bps. Sharing a session and packing them into five-slot windows raised this to 1,722 bps, then fast controls raised it to 2,491 bps. The packet train preserves message boundaries.

## Experimental wire extension

- Both stations must enable `--fast-control`. The first robust CON_REQ advertises flag 0x10 when the bandwidth limit allows 2.4 kHz. If enabled at the receiver, the request estimates at least 0 dB and the initial MCS is at least 3, a short CON_ACK confirms the capability. A repeated request omits the flag. A standard response keeps standard mode.
- A short control uses the same 16-byte payload and CRC16. The 2.4 kHz profile uses two 56-symbol preamble halves and four blocks carrying 336 coded bits in 300 ms. The standard 500 Hz profile lasts 1.645 s. A separate watcher recognizes the short preamble alongside the data and standard control watchers. Short-preamble SNR does not drive data-rate adaptation.
- Eligible positive ACKs and the first disconnect exchange can use the short format. NACKs, disconnect retries and recovery polls use the standard waveform. In fast sessions the acknowledgement sequence identifies the final slot of its window, including padding.
- On ACK timeout the sender queries the window using ACK_POLL (type 9). A robust cached ACK confirms completed delivery. Otherwise a NACK reports the partial bitmap and the next redundancy version in flags bits 0–1 with bit 7 set. The sender polls at most `max_data_rvs` times per window before aborting. An aborted transfer cannot report successful queue drainage.
- The loopback JSON reports separate data, control and turnaround durations. Air seconds model transmitted and decoded waveforms plus configured turnaround. They exclude CPU work, silent timeout waits, and missed incoming waveforms. The CLI checks exact payloads and an acknowledged disconnect. Protocol tests inject missing messages and exercise fading, frequency offset and clock drift.

These experiments do not measure live radios, real relay delays or long-term fading performance. The new wire extension is opt-in. Existing v0.2 stations retain the standard path.
