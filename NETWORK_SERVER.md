# A Fireball Network mailbox over terrestrial IP

A station can leave mail at a trusted node while the recipient is offline.
The recipient collects it on a later poll. The node can also distribute posts
on channels its operator selects. This optional transport uses TLS 1.3 over
TCP. Starting it never starts a modem, transmits RF or contacts anyone else.

## Operator setup

Use a dedicated station directory and private certificate authority that
you administer or trust. Arrange credentials separately for every station.
Fireball supplies no keys or certificates.

1. Give each station a distinct leaf certificate and matching PEM private
   key. A listener needs server authentication usage and a subject alternative
   name (SAN) matching the name its clients expect. A polling client needs
   client authentication usage. A station serving both roles needs both.
   Put the leaf first in the certificate PEM, followed by any intermediates.
2. Give each operator the trust anchor PEM and the SHA-256 fingerprint of each
   authorized peer's leaf certificate over a trusted channel. For example,
   run `openssl x509 -in hub.pem -noout -fingerprint -sha256` on the public
   leaf and remove the label and separators. Use all 64 hexadecimal digits.
   Keep private keys on their own stations.
3. Save a JSON configuration per station. Paths are relative to the
   configuration file unless absolute. Protect this directory and the
   station database with OS account permissions. The unattended process
   needs a readable PEM key without an interactive passphrase.

Here is a hub configuration template. Replace every placeholder with its
actual fingerprint. Unknown fields, duplicated keys and reused peer pins
are rejected.

```json
{
  "ca": "network-ca.pem",
  "cert": "hub.pem",
  "key": "hub.key",
  "peers": {
    "ALICE": {
      "sha256": "<ALICE leaf SHA-256>",
      "accept_relay": true,
      "topics": ["skywave/general"]
    },
    "BOB": {
      "sha256": "<BOB leaf SHA-256>",
      "accept_relay": true,
      "topics": ["skywave/general"]
    }
  }
}
```

ALICE uses this client configuration. BOB uses its own certificate and key
and the same HUB pin.

```json
{
  "ca": "network-ca.pem",
  "cert": "alice.pem",
  "key": "alice.key",
  "peers": {
    "HUB": {
      "sha256": "<HUB leaf SHA-256>",
      "trust_relay": true,
      "topics": ["skywave/general"]
    }
  }
}
```

With only a pin configured, a peer can exchange direct mail and DMs with
the station. Each extra permission is independent.

| Peer setting | Default | Effect |
| --- | --- | --- |
| `topics` | `[]` | Share only these joined channels. Configure matching lists and memberships at both ends. |
| `accept_relay` | `false` | Accept mail for other destinations from this peer. The receiving station must also have relay enabled. |
| `trust_relay` | `false` | Allow transit mail to be routed via this peer and accept content it forwards on behalf of other authors. This includes channel posts and receipts. |

TLS binds the immediate peer to a callsign. The operator of a trusted relay
can read stored mail and assert forwarded authorship. Message CRCs and
receipts do not authenticate the original author. Use a small trust group.
There is no end-to-end encryption or certificate revocation lookup. Remove a
compromised peer or replace a rotated pin and restart affected listeners.

## Run the mailbox

Enable relay on HUB once. For direct exchanges with HUB itself, omit this
step and the extra relay permissions.

```sh
python -m hf_ai_modem.network --root hub-db --station HUB relay on
python -m hf_ai_modem.network.server --root hub-db --station HUB --config hub.json serve
```

The server listens on `127.0.0.1:7943` until interrupted. For a private LAN,
set `serve --bind 192.0.2.10 --port 7943` with the actual numeric local
address. Restrict network access to the intended operators. No discovery,
address exchange, plaintext negotiation or automatic outbound polling occurs.

Configure ALICE to route BOB's mail through HUB and queue a message.

```sh
python -m hf_ai_modem.network --root alice-db --station ALICE route BOB --via HUB
python -m hf_ai_modem.network --root alice-db --station ALICE queue --to BOB --body "See you on the net."
python -m hf_ai_modem.network.server --root alice-db --station ALICE --config alice.json poll --peer HUB --hostname node.example
```

Supply the actual server SAN for `--hostname`. Use `--address` with the
numeric IP to reach a non-local listener. The default address is loopback.
The name is for certificate verification and TLS server name indication.
The application never resolves a peer-supplied name.

1. ALICE's poll leaves the message at HUB. A durable handoff makes its
   status **forwarded**.
2. BOB runs the poll with its own root, station and config. HUB's reply
   delivers the mail. BOB's next poll carries its receipt back to HUB.
3. ALICE polls again. Only a matching end receipt changes the status to
   **delivered**. To send new messages in the other direction, configure
   BOB's route to ALICE via HUB as well.

Each invocation exchanges one request and one response. The listener
prints a JSON event per poll. A client prints its local import counts,
bytes in each direction and outstanding partial file progress. A failed
poll exits with code 2. A peer may have committed the request before the
connection dropped. Poll again to resume by acknowledged prefix. Duplicate
messages are suppressed. A configuration or policy mismatch can block an
entire bundle until corrected.

## Limits and verification

Both ends require a valid chain from the configured CA, a configured leaf
pin and the Fireball Sync ALPN. Clients also verify the certificate SAN.
The listener identifies the client from its pin before announcing station
names and a byte budget. Each direction sends a length-prefixed
[Sync bundle](SYNC.md) limited by the smaller configured budget.
The default is 256 KiB per direction. Set `--max-bytes` before the subcommand
to choose 1 KiB through 2 MiB. Sync's record, partial storage and expiry
limits still apply. Each inbound bundle and its policy checks commit together.

One connection is active at a time, with a requested listen backlog of
eight, at most 256 configured peers and 64 allowed channels per peer.
`--timeout` sets one socket deadline of 1–60 seconds, default 15, across
the handshake and both transfers. Local SQLite work can take additional
time. There is no built-in traffic shaping, durable mailbox disk quota or
automatic retention policy. Monitor storage and access at the host.

Run `python -m pytest -q tests/test_network_server.py` to verify the
transport. Tests use an OpenSSL executable to generate fresh test credentials
in the pytest temporary directory and open only ephemeral loopback listeners.
The running service uses the Python standard library.
