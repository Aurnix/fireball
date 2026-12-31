# Chat airtime

Twelve short DMs and twelve end-to-end delivery receipts took **3.183 seconds**
over simulated HF Direct with batching enabled. Sending the same envelopes
separately took 26.800 seconds. Both runs recovered the original bytes and
marked every DM delivered.

| Simulated link at +20 dB | Separate, 24 transfers | Batched, 2 transfers | Airtime saved |
| --- | ---: | ---: | ---: |
| HF Direct MCS 10 | 26.800 s | 3.183 s | 88.1% |
| Wideband 1m, 16-QAM | 30.600 ms | 5.7375 ms | 81.25% |

The same 2,043 envelope bytes took 1,298 bytes after batching and compression.
Most HF savings came from sharing startup, receipt and turnaround time. In this
trial each unbatched envelope fit the minimum four data blocks. Even at that
size, each Direct transfer took 1.117 seconds including 550 ms of turnaround
and a 150 ms compact link receipt. Batching used one transfer in each direction.
Every DM still had its own end-to-end receipt.

## Reproduce

From a development checkout with the modem dependencies and pytest installed,
run the following command.

```sh
python -m pytest -s -q tests/test_network_batch.py -k chat_airtime
```

The test uses stations TEST1 and TEST2, a fixed clock, repeatable 128-bit IDs,
and twelve numbered messages of the form “Check-in 1, signal is clear.”
Both software modems use seed 42. The HF run uses two Fireball daemons on
simulated 48 kHz audio with combined bursts and compact link receipts. The
wideband run measures complex OFDM waveform duration over AWGN and excludes
radio switching and link ACKs. Its Network receipts still travel in the
reverse direction. No run used radio hardware or required a retry.

The table measures simulated airtime. It excludes queueing, database work
and CPU runtime. All twelve messages were ready before sync began. Batching
adds no collection delay and gives a single isolated message no speedup.
Different content, modulation, interference and packet losses can change
the savings. A failed transfer must retry all its pending envelopes.

## Use

```python
from hf_ai_modem.network.batch import sync_batch
from hf_ai_modem.network.radio import loopback

# a and b are local Network Store instances
report = sync_batch(a, b, transport=loopback, packet_bytes=4096)
```

The same call accepts `hf_ai_modem.wideband.loopback`. Omitting the
transport selects the in-process byte link. Existing `exchange.sync` remains
available for peers that expect only single envelopes.

* `limit` caps envelopes per pass. The three passes are outbound, inbound and
  a final return of any new receipts. Normal offer ordering, next-hop routing,
  loop checks, channel subscriptions, TTL, deduplication and receipt matching
  apply to every envelope.
* `byte_limit` bounds the sum of original envelope lengths across all passes.
  `packet_bytes` bounds each multi-envelope transfer after compression, up to
  65,536 bytes. A larger single envelope passes through unchanged subject to
  the overall byte budget. Direct can fragment it. Wideband accepts up to
  65,536 bytes per transfer.
* `wire_bytes` counts original envelopes. `transport_bytes` counts bytes sent
  through the adapter, including any Direct fragment headers. `batches` counts
  successful transfers including singletons. `saved_bursts` counts avoided
  transport calls. See `chunks` and `attempts` for fragmentation and retries.
* `seconds` comes from the transport. For supported HF settings,
  `standalone_seconds` estimates separate first attempts using the reported
  SNR and turnaround. `saved_seconds` subtracts actual batched airtime from
  that estimate. These two fields are null for transfers without an HF
  estimate. The table above uses measured runs of both alternatives.

## Frame and failure handling

Single envelopes retain their original [Network wire format](NETWORK_WIRE.md).
Multi-envelope frames have the magic bytes `46 42 58 01`, one byte for the
compression flag (0 raw, 1 zlib), a one-byte count from 2 to 64, a body and
a big-endian CRC32 covering everything before the CRC. The decoded body holds
each original envelope prefixed by its unsigned big-endian 16-bit length.
Only the body can be compressed. The frame must fit 65,536 bytes both before
and after compression. Decoding rejects trailing bytes and incomplete streams.

Use `decode_batch(raw, sender=peer)` to check every inner CRC, ensure IDs are
unique within the transfer and bind every previous hop to the named peer.
A relay may forward messages from different original authors. CRC and claimed
callsigns provide no authentication.

Sync compares the received bytes to the transmitted frame and each recovered
envelope to its offer. The receiver accepts the entire group and creates its
receipts in one SQLite transaction. A rejection rolls back that group. Only
after receiver commit does the sender record handoff. An interrupted exchange
can safely offer outstanding items again. Only a matching destination receipt
marks a message delivered.
