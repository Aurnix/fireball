# Wideband Network transfers

The Network adapter carries a whole Fireball envelope through a simulated CP-OFDM link, including mail with up to 1 MiB of attachments. Each packet still accepts at most 65,536 bytes. Every packet goes through the modem's complex IQ transmitter, simulated channel and receiver. All packets must pass their CRC and exact byte comparison before Network can accept the envelope.

## Measured example

A 1,048,576-byte pseudorandom attachment arrived intact at TEST2. A matching receipt returned to TEST1 and changed the sender's stored status to **delivered**. The test used two temporary stores, a 2 MHz profile, +20 dB additive white Gaussian noise, automatic 16-QAM, zero carrier offset and seed 42.

| Direction | Network bytes | Modem input bytes | Packets | Simulated airtime |
| --- | ---: | ---: | ---: | ---: |
| TEST1 to TEST2, file envelope | 1,048,638 | 1,048,961 | 17 | 1.5854625 s |
| TEST2 to TEST1, delivery receipt | 95 | 95 | 1 | 0.0006375 s |
| Total | 1,048,733 | 1,049,056 | 18 | 1.5861000 s |

**Confirmed application throughput was 661.1 kB/s**, or 5.289 Mbit/s, using original file bytes divided by both directions' airtime. Airtime includes the modem preamble, header, error correction, cyclic prefix and padding in each packet. The simulation excludes CPU time, scheduling delays, link acknowledgments and radio switching. There were no retries. A single fixed-seed run cannot establish field reliability.

Reproduce the file transfer from this checkout with the test dependencies installed.

```sh
python -m pytest -q tests/test_network_wide.py::test_full_mebibyte_mail_with_real_iq_and_return_receipt
```

## Use the adapter

For one binary input, run the following command from a shell with binary stdin redirection. The Python environment must have this checkout installed so isolated mode can import Fireball.

```sh
python -I -m hf_ai_modem.network.wide --stdin --json --sender=TEST1 --peer=TEST2 --profile 1m --snr 20 --channel awgn < envelope.bin
```

The command returns a JSON object with `stats` and a base64 `received` field. It runs one transfer in memory, opens no station database and never keys a radio. An invalid or failed transfer exits with status 2 and a JSON error. A destination receipt requires a Network exchange.

From Python, use the adapter as a transport between two existing local stores.

```python
from functools import partial
from hf_ai_modem.network import exchange, wide

transport = partial(wide.loopback, profile="2m", snr_db=20, channel="awgn", seed=42)
report = exchange.sync(source, destination, transport=transport)
```

## Packet format and limits

- Accept 1 through `wire.MAX_WIRE` bytes per transfer, currently 1,082,195. The adapter receives the expected total size from its caller. This preserves all single-packet bytes, even if the input begins with the fragment marker.
- Larger inputs use up to 17 packets, each carrying up to 65,517 data bytes and a 19-byte header in network byte order. The header contains `FQ`, version byte 1, an eight-byte BLAKE2s digest of the complete input, a zero-based 16-bit index, a 16-bit packet count and a 32-bit total byte length.
- The digest identifies the transfer and checks reassembled content. It provides no sender authentication. Reassembly accepts any order and rejects missing, duplicate, mixed, inconsistent or corrupted fragments. An unsuccessful transfer must restart from the beginning.
- The simulator increments the 32-bit channel seed for each fragment and wraps at 2³². Each direction begins at the configured seed. Profiles and modulation stay constant during a transfer.
- `wire_bytes` counts input bytes. `transport_bytes` adds fragment headers. `seconds` sums transmitted IQ samples divided by sample rate. `raw_bps` uses the input size and this transfer's duration. Use the original attachment size and full exchange duration to calculate confirmed file throughput.
