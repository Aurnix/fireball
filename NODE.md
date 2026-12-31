# Fireball Node

Fireball Node moves queued mail, direct messages, posts, reactions and receipts through a pair of folders for each allowed peer. It runs independently of the Skywave window and uses the same local station store. It opens no network sockets, controls no radio and requires no modem weights.

Use an environment with this checkout installed. The examples use fresh relative directories. Keep station databases private and share only the courier folder. For a Skywave station, point `--root` at its existing `.hf-signal-lab/network` directory and use the same callsign.

## Try two stations

Queue one message and process it in three passes. Use the same working directory for every command.

```sh
python -m hf_ai_modem.network --root alpha --station TEST1 queue --to TEST2 --body "Weather check"
python -m hf_ai_modem.network.node --root alpha --station TEST1 --peer TEST2 --spool courier --once
python -m hf_ai_modem.network.node --root bravo --station TEST2 --peer TEST1 --spool courier --once
python -m hf_ai_modem.network --root bravo --station TEST2 list
python -m hf_ai_modem.network.node --root alpha --station TEST1 --peer TEST2 --spool courier --once
python -m hf_ai_modem.network --root alpha --station TEST1 list
```

TEST2 should see one received message. TEST1 should now see **delivered**. Subsequent passes finish acknowledging the return receipt. A local publication merely leaves a file for a peer. A link acknowledgment can establish **forwarded**. Delivery requires a matching receipt from the destination.

## Leave the worker running

Run one command per station in separate terminals. Interrupt with Ctrl+C to stop. Each pass ingests files from every listed peer before offering outbound bundles. This lets a relay move new mail on the same pass.

```sh
python -m hf_ai_modem.network.node --root alpha --station TEST1 --peer TEST2 --spool courier
python -m hf_ai_modem.network.node --root bravo --station TEST2 --peer TEST1 --spool courier
```

The workers can use the same directory on one computer, a mounted courier volume, or distinct directories that a separate operator or file transport exchanges. For removable media, stop the worker before unmounting the volume. An absent mount can leave an ordinary directory at the same path.

| Option | Behavior |
| --- | --- |
| `--root PATH` | Required private directory for station and worker state. |
| `--station CALL` | Required local callsign. `--call` is an alias. |
| `--peer CALL` | Allow one named neighbor. Repeat for more. Required except for `--status`. |
| `--spool PATH` | Shared courier folder. Defaults to `ROOT/spool`. |
| `--topic community/channel` | Offer and accept this joined channel with the listed peers. Repeat for more. |
| `--max-bytes 262144` | Outgoing limit per peer per poll. Valid range is 1,024 to 2,097,152 bytes. |
| `--interval 5` | Seconds between completed passes. Minimum 0.5, maximum 86,400. |
| `--retry-after 300` | Seconds between checks for missing, unacknowledged outgoing files. |
| `--once` | Process one pass and exit. |
| `--json` | Output a single JSON object per pass for log collection. |
| `--status` | Read the last recorded pass without polling or creating a station. |

## Relay through a third station

Routes and relay permissions persist in the station database. A new station starts with relaying off. To test a three-station path, use a fresh spool and the following configuration.

```sh
python -m hf_ai_modem.network --root origin --station A1 route B2 --via R3
python -m hf_ai_modem.network --root relay --station R3 relay on
python -m hf_ai_modem.network --root origin --station A1 queue --to B2 --subject "Check in" --body "Relay test"
```

Run these three workers concurrently, or repeat the sequence with `--once` appended to each command.

```sh
python -m hf_ai_modem.network.node --root origin --station A1 --peer R3 --spool relay-drop
python -m hf_ai_modem.network.node --root relay --station R3 --peer A1 --peer B2 --spool relay-drop
python -m hf_ai_modem.network.node --root destination --station B2 --peer R3 --spool relay-drop
```

The destination receipt follows the reverse path. Check A1 with `python -m hf_ai_modem.network --root origin --station A1 list`. Transit mail stays out of the relay's local inbox. To stop relaying, run `python -m hf_ai_modem.network --root relay --station R3 relay off`.

## Channels

Both stations must join the channel and include it in the worker's `--topic` list. For example, join `field/weather` on each station, then start both workers with `--topic field/weather`. Even the default `skywave/general` channel needs explicit selection. Channel exchange is independent of directed mail relay.

```sh
python -m hf_ai_modem.network --root alpha --station TEST1 join field/weather
python -m hf_ai_modem.network --root bravo --station TEST2 join field/weather
python -m hf_ai_modem.network --root alpha --station TEST1 queue --topic field/weather --body "Local observation"
```

## Courier contract

- TEST1 writes to `courier/to-TEST2/from-TEST1/`. TEST2 writes to `courier/to-TEST1/from-TEST2/`. A slash in a portable callsign becomes an underscore in the folder name.
- Only place [Fireball Sync](SYNC.md) bundles in those directories. The receiver consumes ordinary, nonhidden `.fbn` files directly inside the matching inbox. It ignores subdirectories and temporary files, and skips links. Each pass takes up to 64 inputs per peer, oldest first.
- The worker flushes a temporary `.part` file in the destination directory and publishes it by rename. When copying between separate spools, preserve the relative path and follow the same temporary-file convention. Keep the return path available for progress acknowledgments. Only remove a source copy after successfully publishing its counterpart.
- After a committed import, the worker removes the consumed file. Restarting preserves unfinished transfers. Repeated data can prompt another progress acknowledgment. Empty offers and repeated unchanged acknowledgment-only offers produce no file. A missing data file becomes eligible for another offer after the retry delay.
- Published files are immutable. The sender remembers the transfer ticket and byte offset of each outstanding message across restarts. New mail can travel in later files without copying the old queue into each file. A verified progress acknowledgment immediately frees the next chunk for transfer. A present file whose contents changed raises an error and is left untouched.
- If an offline peer has at least 64 unconfirmed messages or four unfinished file prefixes at the start of a pass, the worker pauses new ordinary offers for that peer. Acknowledgments and delivery receipts can still go through. Other queued messages remain in the station database. Run another pass after collecting replies to resume the queue.
- Rejected files move to `to-TEST2/quarantine-TEST1/` on the receiving side. Inspect them with `python -m hf_ai_modem.network inspect PATH`. A malformed item can coexist with valid records already accepted from that file. Correct routing, station clocks or permissions before reoffering. Retain or clear the quarantined files according to local policy.
- Use a trusted, access-controlled courier directory. Bundles are readable. Sender checks, route checks, and checksums do not authenticate a person's identity. Anyone with folder access may be able to read, alter, remove or introduce traffic. Do not give untrusted users write access to the folders or station database.

## Monitor

```sh
python -m hf_ai_modem.network.node --root alpha --station TEST1 --status --json
```

The `fireball.node.v1` report contains a Unix timestamp, station, spool, active relay policy and topics, plus per-peer counts of consumed and published files, accepted messages, acknowledgments, receipts, relayed messages, skips and rejections. An import also reports incomplete transfer counts and bytes. The timestamp describes the most recent completed pass. Check its age before relying on a status report. Capture the continuous JSON stream to retain earlier rejection reasons. No message body or attachment bytes are logged.

The `waiting` count tracks outgoing messages and receipts awaiting confirmation of the current byte range. It can stay positive while the courier is in transit.

A healthy pass returns exit status 0. A skipped link, quarantine or peer error returns 1 for `--once` or `--status`. Setup or command errors return 2. In continuous mode, transient storage errors are reported and retried on later passes.
