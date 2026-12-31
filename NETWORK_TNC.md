# Connected-mode Network bridge

`python -m hf_ai_modem.network.tnc` exchanges resumable Network bundles
with one explicitly named peer through the existing Fireball connected ARQ
TNC. It uses two local TCP streams. The command stream controls one session
and verifies station identity. The data stream carries binary turns.

**The default is a local preview.** It opens no TCP connection. The two
live roles require a separate `--allow-live` choice, and each invocation
handles at most one session. The bridge never starts a live radio daemon
or changes its callsign, audio devices, bandwidth or codec settings.

## Start offline

Use the same station directory as the Network CLI. For example, with two
test profiles in a local directory, run the following commands.

```sh
python -m hf_ai_modem.network --root ./lab --station TEST1 queue --to TEST2 --body "Weather report"
python -m hf_ai_modem.network.tnc --root ./lab --station TEST1 --peer TEST2
python -m hf_ai_modem.network.tnc --root ./lab --station TEST1 --peer TEST2 --simulate
```

The preview reports up to 64 eligible messages and their total envelope
bytes. The actual session also carries framing, partial chunks and replies.

The simulation takes disposable SQLite snapshots of both local stations.
A missing station becomes an empty temporary profile. Two connected
Fireball daemons exchange data over virtual 48 kHz passband audio with
null PTT. Two temporary TNC servers bind ephemeral IPv4 loopback ports.
The command and data clients use those exact ports. The simulation avoids
existing TNC services and leaves the original queues and delivery states
unchanged. It accepts `--snr` (5, 10, 15 or 20 dB) and `--seed`.

For automated tests, `tnc.simulate(a, b, options=tnc.Options(...))`
operates directly on the supplied test stores. This lets two simulated
sessions exercise durable resume after restarting both stores. The CLI
adds the snapshot step.

## One operator-initiated session

Both operators need dedicated, idle Fireball TNCs running in **connected
mode**. Each TNC should be bound to 127.0.0.1 with matching command and
data ports. The defaults are 8300 and 8301. Use `--cmd-port` and
`--data-port` together for a different local pair. The bridge supports
IPv4 loopback only. Before enabling a live session, check the configured
station, peer, pending traffic, route table, relay settings and channels.

1. Both operators run the preview for their respective local station and
   remote peer. Each station needs an existing Network database for live
   operation.
2. Select the same byte budget, round count and optional channel set at
   both ends. Use `--topic community/channel` once per channel, up to 16.
   Both operators must already have joined each channel. With no topic
   options, no channel messages are exchanged. Existing Network routes
   and station relay policy still apply to directed traffic.
3. The answering operator adds `--answer --allow-live` to the preview
   invocation. The calling operator adds `--call --allow-live` at their
   end. **Both roles may transmit.** The caller initiates CONNECT and
   sends DISCONNECT at the end. The answering bridge handles a single
   named caller within the deadline. Neither role loops to another peer.

The default session allows four request/reply rounds, each direction
carrying up to 2,048 bundle bytes per round. The command-line bounds are
`--rounds 1..32`, `--max-bytes 1024..16384` and `--timeout 1..900` seconds
(default 180). Each station enforces one absolute deadline across socket
operations. The answerer's clock starts before the call. Allow sufficient
time for the lower-rate handshake, data, ARQ retries and closing exchange.

## Framing and progress

Every frame has a 33-byte big-endian header (`!4sBBB8s8s8sH`), its exact
declared payload, and a four-byte IEEE CRC32 of the header plus payload.
The fields are magic `FTN` and version byte 1, message type, round number,
ARQ session ID, random eight-byte exchange nonce, zero-padded ASCII sender
and peer, then unsigned 16-bit payload length. Receivers read exact lengths
across split or coalesced TCP writes and reject oversized frames before
reading a body. Command lines are limited to 8,192 bytes.

The caller chooses a fresh nonce. HELLO (type 1) and READY (2) use round
zero. Each carries the round limit, two-byte turn budget, and a 16-byte
BLAKE2s digest of the sorted, unique channel names joined with LF. A
mismatch stops the exchange before either side writes a bundle. Each
subsequent round is strictly half-duplex. The caller sends OFFER (3),
then the answering station sends REPLY (4). Each turn contains one Network
bundle. Both parties stop after a round with zero data chunks in either
direction or at the round limit.

The bridge checks the Fireball banner and STATUS, the local callsign,
connected mode, peer and session ID before data writes and after frame
reads. It also verifies the frame identity and nonce, then passes the
expected peer and selected topics to the bundle importer.

* An export records the attempted byte range. A socket write, TNC TX
  notification or ARQ acknowledgment cannot mark mail delivered.
* The importer saves verified prefixes in SQLite. The next reverse bundle
  can prove progress at the receiving station. An interrupted session can
  retry the last unconfirmed prefix. Only a matching destination receipt
  advances the originating message to delivered.
* The JSON result reports full frame bytes sent and received, imported
  messages, relays, destination receipts, bundle acknowledgments, duplicate
  records and incomplete bytes. `quiet=false` means the round limit was
  reached with data still moving. Start another operator-approved session
  to carry remaining data or confirmations. `quiet=true` describes this
  pair and channel selection only.

## Limits

The existing TNC broadcasts to all local clients and provides no exclusive
lease or atomic binding of its two TCP sockets. Use a dedicated instance,
with no other control or data clients. Application checks cannot prevent
another process from changing the radio between STATUS and a write. The
underlying daemon controls incoming radio connections and may independently
respond to other callers. This bridge checks the peer before exchanging
Network traffic. It cannot enforce a radio-level caller allowlist.

The nonce, checksums and prefix proofs detect stale or damaged data.
They provide no sender authentication or confidentiality. After a failure
the bridge makes a bounded attempt to abort only the still-matching local
session. If the command connection is lost, inspect the local TNC before
trying again. Previously committed imports and receipt progress remain
available. Validation used isolated software TNCs and synthetic streams.
Live radio operation has not been tested.
