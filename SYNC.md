# Fireball Sync files

Fireball Sync moves [Network envelopes](NETWORK_WIRE.md) between two station
databases in bounded binary `.fbn` files. Copy the files by hand or use a
paired folder worker. The bundle codec uses the Python standard library and
does no radio or Internet I/O. File contents are readable. Checksums detect
damage, but they do not authenticate a callsign or protect confidentiality.
Only accept files from trusted peers.

## Carry mail between two computers

1. On station A, queue a message for B and export a file addressed to B.
2. At B, inspect the file and check both callsigns. Import it into B's
   database, then export a return file addressed to A.
3. Import the return file at A. Repeat in both directions while there are
   data chunks or outstanding receipts. Keep each station's database between
   rounds. Each export resumes at the last verified byte offset.
4. If a file goes missing, export again. Without feedback the sender repeats
   its last unconfirmed range. Already accepted messages have one stored copy.

Export leaves mail **queued**. A complete next-hop acknowledgment can move it
to **forwarded**. Only a matching receipt from the destination marks it
**delivered**. That receipt travels as its own envelope and needs a return
path. An exported ACK is suppressed until its data is offered again. If an
ACK file is lost, the original station exports again from its last confirmed
offset. This gives the receiver another chance to send the ACK. When the
stations agree and nothing new is queued, neither needs to send an idle file.

A late first fragment can arrive after the full envelope crossed another
link. When it matches the exact stored bytes, the receiver can acknowledge
the offered prefix without reserving another transfer slot. For directed
mail, up to eight validated previous hops can carry a returning receipt.
A late copy via another relay leaves the original arrival label intact.

### Example with isolated local stores

This example exchanges a local test message using in-memory file bytes and
separate temporary databases. On real stations, carry the returned bytes
unchanged and use the expected peer callsign on import.

```python
from tempfile import TemporaryDirectory
from hf_ai_modem.network.bundle import export_bundle, import_bundle, inspect_bundle
from hf_ai_modem.network.store import Store

with TemporaryDirectory() as root:
    a = Store.at(root, "TEST1")
    b = Store.at(root, "TEST2")
    a.queue({"kind": "mail", "to": b.call, "subject": "Check-in", "body": "Ready."})
    for source, target in ((a, b), (b, a), (a, b)):
        raw = export_bundle(source, target.call, max_bytes=65536)
        print(inspect_bundle(raw))
        report = import_bundle(target, raw, peer=source.call, allowed_topics=(), allow_relay=False)
        if report["errors"]:
            raise ValueError(report["errors"])
    assert a.snapshot()["messages"][0]["status"] == "delivered"
```

## Scope and limits

- `export_bundle(store, peer, *, topics=(), max_bytes=262144)` uses the same
  routes, priorities, relay rules, trash exclusions and expiration checks as
  a live Network exchange. Only explicitly listed channels that the source has
  joined are offered. The size budget includes all framing and acknowledgments.
  Choose 1 KiB through 2 MiB. A 1 MiB incompressible attachment typically takes
  17 forward files at 64 KiB with return feedback between rounds.
- `inspect_bundle(raw)` checks framing and the outer CRC without accessing a
  station. It returns sender, recipient, record, chunk and ACK counts, the
  combined data payload length and the file size in bytes. It cannot verify
  delivery, subscriptions or complete message contents.
- `import_bundle(store, raw, *, peer=None, allowed_topics=None, allow_relay=True)`
  checks the destination and optionally the claimed sender. The station must
  have joined a channel or enabled relaying to accept that traffic. Narrow
  these permissions per peer with an explicit topic list and relay switch.
  Structural errors, address mismatches and explicit link policy violations
  raise `ValueError` and reject the transaction. Other invalid records appear
  in `errors`, while valid siblings can commit. Review errors before discarding
  the source file.
- The report includes `sender`, `received`, `relayed`, `receipts`, `duplicates`
  and newly completed next-hop handoffs in `acked`. For this sender,
  `partial_files` counts unfinished envelopes, `partial_bytes` gives stored
  prefix bytes and `partial_total_bytes` gives their combined expected length.
  Completed transfers leave the partial totals.
- A station reserves at most 16 MiB across 64 incomplete incoming envelopes.
  The sender ledger and completed ACK cache each retain up to 2,048 entries.
  Expired rows are reclaimed on the next import or export. Accepted messages
  and their attachments remain in the ordinary station store.

## Binary format v1

All integers use unsigned big-endian encoding. The header is `FSB`, version
byte 1, sender and recipient as two NUL-padded 8-byte ASCII callsigns, and a
16-bit record count up to 64. A final 32-bit CRC32 covers every preceding
byte. Empty bundles contain just the header and CRC. Reject trailing bytes.

Each record has a one-byte kind (1 data, 2 ACK), 16-byte envelope ID, 8-byte
transfer ticket, 16-byte whole-wire fingerprint, four 32-bit integers
(expiration in Unix seconds, total wire length, offset, data length), then a
16-byte prefix checksum followed by the specified data bytes. Hashes use the
first 16 bytes of SHA-256. Data records carry the hash of the prefix ending
after the included range. ACK records have no payload and carry the hash of
the ticket followed by the prefix ending at the acknowledged offset.

Reverse files prioritize recently received progress while reserving room for
outgoing data. The sender checks the ticket, previously offered range and
checksum against its own wire bytes. A receiver missing its partial state can
request a restart at offset zero. On completion the receiver checks the
whole-wire fingerprint, Network CRC, envelope ID, expiry and ordinary routing
rules before committing the message, any receipt, and the final ACK together.
No sender or receiver database is transferred.
