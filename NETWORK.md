# Fireball Network

Fireball carries mail, direct messages, channel posts, replies, reactions and files between stations. Each callsign has a persistent SQLite mailbox. You can queue traffic before a link is available, exchange only missing envelopes, and collect receipts on a later contact. The same station files work in [Skywave](https://github.com/Aurnix/hf-signal-lab/tree/astra/improvements) with its matching Network snapshot.

No Winlink account, L4 model, model weights or sound device is needed. The first exercise stays on one computer. It never connects to a server or keys a radio.

## Run a two-station exercise

Use Python 3.11 or newer in a virtual environment. Install this checkout with `python -m pip install -e .` and use an empty directory for `--root`. Run these commands from the same working directory.

```sh
python -m hf_ai_modem.network --root lab --station TEST1 init
python -m hf_ai_modem.network --root lab --station TEST2 init
python -m hf_ai_modem.network --root lab --station TEST1 queue --to TEST2 --subject Check-in --body "Bridge crew ready."
python -m hf_ai_modem.network --root lab --station TEST1 queue --dm --to TEST2 --body "How is the copy?"
python -m hf_ai_modem.network --root lab --station TEST2 queue --topic skywave/general --body "Net open. @TEST1 please check in."
python -m hf_ai_modem.network --root lab --station TEST1 sync TEST2
python -m hf_ai_modem.network --root lab --station TEST1 list
python -m hf_ai_modem.network --root lab --station TEST2 status
```

The first two messages at TEST1 should show `delivered`. The post arrives at TEST1, and TEST2 records the handoff. Running sync again on an idle pair should transfer zero envelopes. `sync` requires the peer profile to exist locally. For a peer on another computer use one of the other links below. Creating a local profile for a remote callsign can produce a valid local receipt.

Leave off `--root` to share the current OS user's persistent Skywave mailbox directory, `~/.hf-signal-lab/network`. Both applications must use the same OS profile. Use `stations` to list callsigns and `--help` after a subcommand for its options. Keep all database files together, including any active SQLite WAL. Never put the live databases in a shared sync folder.

## Choose a link

| Goal | Entry point | What the result measures |
| --- | --- | --- |
| Check routing on one computer | `sync TEST2` | Local database exchange, zero modeled airtime |
| Measure short HF conversations | `sync TEST2 --modem --snr 20 --turnaround-ms 550` | Encoded 2.4 kHz audio, link ACKs and return envelopes. Use `--individual` to disable [batching](CHAT_AIRTIME.md). |
| Continue a large file over short contacts | `sync TEST2 --resume --rounds 2` then `progress TEST2` | Up to two [turns each way](NETWORK_RESUME.md). Confirmed prefixes survive restarts. |
| Test a wider channel | `sync TEST2 --wideband 2m --snr 20 --channel multipath` | [Complex IQ modem](docs/WIDEBAND.md), with [64 KiB packet segmentation](WIDE_TRANSFERS.md). `2m` selects **2 MHz active bandwidth** at 2.56 MS/s. |
| Carry traffic between offline peers | `export TEST2 outbound.fbn` and `import TEST1 outbound.fbn` at TEST2 | [Bounded transfer files](SYNC.md). Take a return file back for feedback. Add `--topic skywave/general` to export posts. |
| Run an unattended file courier | `python -m hf_ai_modem.network.node --help` | [Opt-in folder worker](NODE.md) with explicit peer and channel permissions, retries and health reports |
| Leave mail at an IP relay | `python -m hf_ai_modem.network.server --help` | [Trusted mailbox](NETWORK_SERVER.md) with mutual TLS, explicit peer policy and separately provisioned keys |
| Connect through a TNC | `python -m hf_ai_modem.network.tnc --help` | [Operator-controlled bridge](NETWORK_TNC.md). Default preview is offline. Try `--simulate` with temporary copies before considering hardware. |

Queue fresh items for each test. Running a second experiment on an already synchronized mailbox measures an idle link. The audio and IQ options are software simulations. A hardware TNC is a separate operating path. No HF or wideband rate here is a measurement of your radio.

## Delivery and routing

* **Queued** means stored locally. **Forwarded** means a neighbor acknowledged the complete envelope. **Delivered** requires a receipt referencing the original ID, sender, destination and immutable content. A receipt does not indicate that someone read the message.
* A public post is **published** at the source. Each subscribed peer has independent progress. An outgoing message's local `handoff` records the most recent confirming neighbor and link, time and number of distinct peers. `arrival` describes this station's observation of the final hop of a received item or delivery receipt. Neither field travels in the [wire format](NETWORK_WIRE.md).
* Direct delivery is eligible when the destination itself is present. For a relay, set `route TEST2 --via HUB` at TEST1 and `relay on` at HUB. Exchange TEST1 ↔ HUB, then HUB ↔ TEST2, then TEST1 ↔ HUB. Each hop must permit the traffic. Receipts can return via acknowledged incoming neighbors. A specific route overrides the `*` default. Forwarding starts disabled.
* Use `join field/weather` on both stations to create a shared channel. The channel name is a public subscription. A channel name conveys no membership verification. A relay can read stored messages. Call signs on open links are self-declared. A successful CRC or receipt alone cannot authenticate an operator. IP authentication covers the connected neighbor.
* A message supports a 180-byte UTF-8 subject, a 32 KiB UTF-8 body and up to four files totaling 1 MiB. Default expiry is 14 days with a limit of five relay hops. Use `--reply ID` to reference a parent. Retry an unconfirmed item using its existing ID so a duplicate stays a single item. Sync station clocks before comparing timestamps.

## Reproduce the performance report

Install test dependencies with `python -m pip install -e ".[dev]"`. From this repository, run

```sh
python -m pytest -q
python benchmarks/bench_network.py --output bench
python benchmarks/network_sweep.py --output sweep --trials 16
python benchmarks/network_report.py bench/network.json sweep/sweep.json network-report.html
```

The standalone report checks 38 fixed cases and the [256-trial paired study](NETWORK_SWEEP.md). Its rates use original application bytes divided by simulated airtime. A separate one-way packet rate excludes the return path. Network rates include the return receipt. HF includes the selected turnaround and compact link ACK. Wideband excludes switching time and link-layer acknowledgments. CPU time, channel access delays and time waiting for the next contact are separate costs.
