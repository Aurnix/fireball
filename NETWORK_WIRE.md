# Fireball Network wire format, version 1

The Network envelope carries one application message. Direct moves its bytes
between two adjacent stations. A relay keeps the original ID, author, final
destination, content and expiration time, then appends its own callsign to
`hops` before re-encoding. A Direct acknowledgment confirms one packet at the
next radio. A Network receipt references the original message ID and can
travel back through relays.

The codec in `src/hf_ai_modem/network/wire.py` uses only Python's standard
library. It does no file I/O, routing, clock checks or radio operations.
Checksums detect corruption. No part of this format authenticates the sender
or protects message confidentiality. Treat received bytes and filenames as
untrusted. The application decides whether and where to save attachments.

## Encode and decode

```python
from hf_ai_modem.network.wire import Envelope, callsign, decode, encode, new_id

message = Envelope(
    id=new_id(), kind="dm", sender=callsign("w1aw"), to="TEST",
    created=1760000000, expires=1760010000, body="Hi",
)
data = encode(message)
assert decode(data) == message
```

Allocate an ID once with `new_id()` (UUID4). Store IDs and optional parent
IDs as 32 lowercase hex digits. Set `created` and `expires` to unsigned
32-bit Unix seconds, with a positive lifetime of at most 90 days. The
receiving application checks expiry against its clock. Encoding and decoding
raise `ValueError` on invalid content.

| Kind | Destination | Parent | Content |
| --- | --- | --- | --- |
| 0 mail | Callsign | Optional | Text or files |
| 1 dm | Callsign | Optional | Text or files |
| 2 post | Topic | Optional | Text or files |
| 3 reaction | Callsign or topic | Required | One nonempty line, up to 64 UTF-8 bytes |
| 4 receipt | Callsign | Required | Optional text, up to 180 UTF-8 bytes |

Set the unused destination field (`to` or `topic`) to an empty string.
Topics consist of two lowercase ASCII slugs separated by a single slash.
Each slug matches `[a-z0-9][a-z0-9_-]{0,31}`. Callsigns contain 1 through
8 uppercase ASCII letters, digits, slashes or hyphens with at least one
alphanumeric character. Use `callsign()` to trim and uppercase user input.
The ordered relay path excludes both endpoints and cannot repeat a station.
The allowed number of relays is 0 through 8 and defaults to 5.

## Binary layout

Integers use network byte order. Lengths count bytes. Fixed header fields
use `struct.Struct("!3sB16sIIB")` and occupy 29 bytes.

| Field | Bytes | Encoding |
| --- | ---: | --- |
| Magic and version | 3 | Hex `46 4e 01` |
| Flags | 1 | Kind in bits 0–2, priority in 3–4, parent in 5, DEFLATE in 6, topic in 7 |
| Message ID | 16 | Raw ID bytes |
| Created, expires | 4 each | UTC Unix seconds |
| Route | 1 | Relay limit in high nibble, prior relay count in low nibble |
| Sender | 6 | Packed callsign |
| Destination | Variable | Packed callsign or one byte length followed by ASCII topic |
| Parent | 0 or 16 | Raw ID bytes if bit 5 is set |
| Relay path | 6 per relay | Packed callsigns in traversal order |
| Content | Variable | Plain or one raw DEFLATE stream |
| Checksum | 4 | IEEE CRC32 over every preceding transmitted byte |

Priority values are 0 low, 1 normal and 2 high. Callsigns use eight
six-bit indices, most significant first, into
`" ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789/-"`. Space (index zero) pads the
right edge. Content begins with one byte for the subject length, then one
byte for the file count, then the UTF-8 subject (at most 180 bytes).
Each file uses a one-byte name length, four-byte data length, UTF-8 name,
then binary data. The remaining bytes form the UTF-8 message body (at most
32,768 bytes). The envelope permits four files totaling at most 1 MiB.
Names are printable basenames up to 120 UTF-8 bytes. Blank names, dot and
double-dot names, slashes, backslashes and colons are rejected.

The encoder uses raw DEFLATE with a 32 KiB window only if the content
shrinks. The decoder verifies CRC32 before inflating, bounds the inflated
content, and rejects incomplete streams, concatenated streams and trailing
compressed bytes. The entire envelope may occupy at most 1,082,195 bytes.
Routing and duplicate detection should use the stable ID since representation
and path can vary between encoders and relays.

### Interoperability fixture

With the example above and ID `00000000000000000000000000000000`, the
complete 49-byte envelope is

```text
464e01090000000000000000000000000000000068e7780068e79f1050
5dc0570000005054d4000000000048699a3aaafe
```

## Direct transport

Use `radio.send_wire(daemon, peer, data, mcs=10, attempts=3)` with an
already-running Direct station. This API sends packets through that station.
It does not open a device. Configure `packet_mode=True` and `use_l4=False`.
To enable the shorter waveform set `variable_burst`, `combined_burst` and
`compact_receipt` to true. The sender sizes fragments for the lower of the
initial and configured retry rates. It raises `RuntimeError` on an unconfirmed
packet. The caller can retry with the same message ID.

Use `radio.recv_wire(daemon, timeout_s=10, reassembler=decoder)` on the
listening station. Keep one `decoder = radio.Reassembler()` across polls.
A timeout returns `None`. Call `wire.decode` on each complete byte string
before submitting it to the store. De-duplicate complete messages by ID.

One envelope that fits the Direct packet capacity goes over the air
unchanged. Longer messages use 19-byte fragment headers
(`!3s8sHHI`) followed by consecutive slices. The fields in order are

| Field | Bytes | Value |
| --- | ---: | --- |
| Magic | 3 | Hex `46 46 01` |
| Fingerprint | 8 | BLAKE2s of the complete input with digest size 8 |
| Index | 2 | Zero-based |
| Count | 2 | Total packets in this transfer |
| Length | 4 | Total bytes before fragmentation |

The width of every nonfinal slice equals five times the selected MCS slot
capacity minus 19. The last slice ends at the advertised byte count. The
adapter also escapes empty input and arbitrary byte strings beginning with
the fragment magic using this format. The receiver checks geometry and
fingerprint, accepts out-of-order pieces and ignores identical duplicate
pieces while pending. It expires partial transfers after five idle minutes
and limits unfinished transfers to eight and their declared bytes to twice
the envelope limit.

### Offline passband verification

```python
from hf_ai_modem.network.radio import loopback

received, stats = loopback(data, "W1AW", "TEST", snr_db=20, turnaround_ms=550, seed=42)
assert received == data
print(stats)
```

This runs two Direct daemons on a simulated 48 kHz audio cable with white
noise and null PTT. It selects the existing AWGN recommendation at zero
margin, bounded to MCS 3–10. An unconfirmed chunk or mismatched reconstruction
fails the run. Reproducible inputs include the channel seed, first token and
the exact envelope bytes.

`wire_bytes` counts the original input. `transport_bytes` includes fragment
headers once. `attempts` includes retransmissions. `seconds` sums transmitted
waveform durations in both directions plus half the modeled turnaround per
transmission. In the offline result this includes replies that were sent but
lost. A transmitting station alone can account only for heard replies.
`raw_bps` divides the original input bits by this modeled airtime. These
figures exclude CPU time, queueing and waits for a missing acknowledgment.
