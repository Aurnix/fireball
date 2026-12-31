"""Reproduce the Fireball Network software benchmark with an installed checkout.

    python benchmarks/bench_network.py --output network-bench
    python benchmarks/bench_network.py --suite wideband --output network-wideband

Fresh temporary stores, fixed input and receipt IDs, no station profiles or RF.
Network speed counts the original text and binary files once, divided by all
simulated airtime through destination receipts. One-way IQ speeds are separate.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import math
from pathlib import Path
import platform
import random
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import UUID
import zlib

import numpy as np
import scipy

from hf_ai_modem.network import batch, exchange, radio, wire
from hf_ai_modem.network.airtime import packet_budget
from hf_ai_modem.network.store import Store, compose
from hf_ai_modem import wideband

SOURCE, DESTINATION = "TEST1", "TEST2"
CLOCK = 1800000000
SEED = 42
RANDOM_FILE = random.Random(8021).randbytes(8192)
CHAT = (
    "Are you at the ridge yet?",
    "I can hear the beacon on the east trail.",
    "Copy. Moving the antenna away from the van.",
    "Signal is up two bars now.",
    "Can you check the battery voltage?",
    "12.8 V under load. Solar panel is in shade.",
    "Switching to the spare after lunch.",
    "Forecast still looks clear until 1800 UTC.",
    "There is some wind near the lake.",
    "The trail junction sign is missing.",
    "Stay left after the wooden bridge.",
    "Thanks, I can see the tent from here.",
    "Do we have a spare coax adapter?",
    "Try the green box by the logbook.",
    "Found it. We need two more stakes.",
    "I'll bring those up on the next trip.",
    "The south path is muddy but open.",
    "Any word from the lookout?",
    "They logged four contacts this morning.",
    "Please send the photo at preview size.",
    "Got it. The white dots are gulls.",
    "Nice! Can you save the full version?",
    "Saved on the camera. Heading back at 16:15.",
    "Will you pass the water stop?",
    "Yes, about twenty minutes from now.",
    "Leave the blue bottle by the bench.",
    "OK. I have your spare cable too.",
    "We just packed the wire dipole.",
    "Confirm the next check-in time?",
    "1700 UTC on the usual frequency.",
    "Copy that. Closing the laptop now.",
    "Good work today. See you at base.",
)


def messages(workload: str) -> list[dict]:
    if workload == "mail":
        return [dict(kind="mail", to=DESTINATION, subject="Check-in", body="At base. Next call at 1700 UTC.")]
    if workload in ("dm12", "dm32"):
        return [dict(kind="dm", to=DESTINATION, body=text) for text in CHAT[:int(workload[2:])]]
    data = {"random4k": RANDOM_FILE[:4096], "repeat4k": b"WX-OK | " * 512, "random8k": RANDOM_FILE}[workload]
    file = dict(name="sample.bin", data=base64.b64encode(data).decode("ascii"))
    return [dict(kind="mail", to=DESTINATION, body="", files=[file])]


def _id(rng: random.Random) -> str:
    return UUID(int=rng.getrandbits(128), version=4).hex


def _verify(condition: bool, error: str) -> None:
    if not condition:
        raise ValueError(error)


def _records(store: Store):
    with store.transaction(write=False) as db:
        return {row["id"]: (row["wire"], row["status"]) for row in db.execute("SELECT id,wire,status FROM messages")}


def _verify_stores(a: Store, b: Store, expected: dict[str, bytes]) -> int:
    sent, received = _records(a), _records(b)
    _verify(sent.keys() == received.keys() and len(sent) == 2 * len(expected), "Unexpected record count")
    parents = set()
    receipt_bytes = 0
    for ident, (raw, status) in sent.items():
        other, dest_status = received[ident]
        _verify(raw == other, "Sender and recipient stored different bytes")
        if ident in expected:
            _verify(raw == expected[ident] and (status, dest_status) == ("delivered", "received"),
                    "Missing delivery confirmation or altered content")
        else:
            receipt = wire.decode(raw)
            _verify(receipt.kind == "receipt" and receipt.sender == DESTINATION and receipt.to == SOURCE,
                    "Invalid return receipt")
            parents.add(receipt.parent)
            receipt_bytes += len(raw)
    _verify(parents == expected.keys(), "Missing receipt for a message")
    return receipt_bytes


def _transport(profile: str, snr_db: int, turn: int | None, channel: str):
    def transfer(data: bytes, sender: str, peer: str):
        if profile == "hf":
            result, stats = radio.loopback(data, sender, peer, snr_db=snr_db, turnaround_ms=turn, seed=SEED)
        else:
            result, stats = wideband.loopback(data, sender, peer, profile=profile, snr_db=snr_db,
                                               channel=channel, seed=SEED)
        _verify(stats["verified"] is True and result == data and stats["wire_bytes"] == len(data),
                "Transport bytes not verified")
        _verify(math.isfinite(stats["seconds"]) and stats["seconds"] > 0 and
                stats["attempts"] >= stats["chunks"] >= 1, "Invalid modem timing or attempts")
        return result, stats
    return transfer


def _network(root: Path, row: dict, transfer) -> dict:
    a, b = (Store.at(root, call, clock=lambda: CLOCK) for call in (SOURCE, DESTINATION))
    drafts = messages(row["workload"])
    expected = {}
    inputs, returns = random.Random(1049), random.Random(3328)
    size = 0
    for draft in drafts:
        ident = _id(inputs)
        envelope = compose(SOURCE, draft, now=CLOCK, ident=ident)
        expected[ident] = wire.encode(envelope)
        size += len(envelope.body.encode()) + len(envelope.subject.encode()) + sum(len(f.data) for f in envelope.files)
        a.queue(draft, ident=ident)
    row.update(messages=len(expected), payload_bytes=size, forward_wire_bytes=sum(map(len, expected.values())))
    legs = []

    def measured(data, sender, peer):
        result, stats = transfer(data, sender, peer)
        legs.append((sender, stats))
        return result, stats

    # IDs are random-looking to avoid artificially compressing metadata.
    # Isolate this substitution to the temporary receiver's receipt generator.
    with patch.object(exchange, "new_id", side_effect=lambda: _id(returns)):
        if row["mode"] == "batch":
            budget = packet_budget(row["snr_db"]) if row["profile"] == "hf" else 65536
            report = batch.sync_batch(a, b, transport=measured, packet_bytes=budget)
        else:
            report = exchange.sync(a, b, transport=measured)
    _verify(not report["errors"], " / ".join(report["errors"]))
    _verify(not report["more"] and report["sent"] == report["receipts"] == len(expected),
            "Incomplete network exchange")
    receipt_bytes = _verify_stores(a, b, expected)
    _verify(report["wire_bytes"] == row["forward_wire_bytes"] + receipt_bytes, "Envelope accounting mismatch")
    forward = sum(s["seconds"] for sender, s in legs if sender == SOURCE)
    reverse = sum(s["seconds"] for sender, s in legs if sender == DESTINATION)
    _verify(math.isclose(report["seconds"], forward + reverse), "Receipt timing mismatch")
    total = report["seconds"]
    details = dict(receipt_wire_bytes=receipt_bytes, wire_bytes=report["wire_bytes"],
                   network_receipts=report["receipts"], forward_s=forward, receipt_exchange_s=reverse,
                   payload_bps=size * 8 / total, payload_kB_s=size / 1000 / total)
    return _summarize(row, [item for _, item in legs], details)


def _summarize(row, legs, details):
    def total(key):
        return sum(s[key] for s in legs)

    if row["profile"] == "hf":
        details.update(link_receipts=total("receipts"), link_receipt_s=total("receipt_s"),
                       turnaround_s=total("turnaround_s"), tx_s=total("tx_s"))
        _verify(math.isclose(total("seconds"), total("receipt_s") + total("turnaround_s") + total("tx_s")),
                "HF timing components do not sum to total airtime")
    else:
        details.update(occupied_hz=legs[0]["occupied_hz"], sample_rate_hz=legs[0]["sample_rate_hz"])
    return dict(row, **details, verified=True, error="", seconds=total("seconds"),
                mcs=legs[0]["mcs"], transfers=len(legs), chunks=total("chunks"), attempts=total("attempts"),
                retries=total("attempts") - total("chunks"), transport_bytes=total("transport_bytes"))


def trial(workload: str, mode: str, profile: str, snr_db: int, turn=None, channel="awgn") -> dict:
    packet = mode == "packet"
    row = dict(scope="one_way" if packet else "network", workload=workload, mode=mode, profile=profile,
               channel=channel, snr_db=snr_db, turnaround_ms=turn, seed=SEED)
    transfer = _transport(profile, snr_db, turn, channel)
    try:
        if packet:
            size = len(RANDOM_FILE)
            row.update(payload_bytes=size)
            _, stats = transfer(RANDOM_FILE, SOURCE, DESTINATION)
            return _summarize(row, [stats], dict(packet_bps=size * 8 / stats["seconds"],
                                                  packet_kB_s=size / 1000 / stats["seconds"]))
        with TemporaryDirectory(prefix="fb-bench-") as folder:
            return _network(Path(folder), row, transfer)
    except (RuntimeError, ValueError, OSError, TimeoutError) as exc:
        # An incomplete transfer earns no speed. Keep unknown timing and counts blank.
        return dict(row, verified=False, error=str(exc))


def matrix(suite):
    if suite in ("all", "hf"):
        for turn in (550, 350):
            yield "mail", "individual", "hf", 20, turn
            for workload in ("dm12", "dm32"):
                for mode in ("individual", "batch"):
                    yield workload, mode, "hf", 20, turn
        for workload in ("random4k", "repeat4k"):
            yield workload, "individual", "hf", 20, 550
        yield "dm12", "batch", "hf", 10, 550
        yield "random4k", "individual", "hf", 10, 550
    if suite in ("all", "wideband"):
        for channel, snr in (("awgn", 20), ("awgn", 30), ("multipath", 20)):
            for profile in wideband.PROFILES:
                yield "random8k", "packet", profile, snr, None, channel
            for profile in ("1m", "2m"):
                yield "random8k", "individual", profile, snr, None, channel


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True, help="Destination for network.json and network.csv")
    parser.add_argument("--suite", choices=("all", "hf", "wideband"), default="all")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in matrix(args.suite):
        row = trial(*case)
        rows.append(row)
        print(*case, "verified" if row["verified"] else row["error"], file=sys.stderr, flush=True)
    results = dict(schema="fireball.bench.network.v1", suite=args.suite, clock=CLOCK, seed=SEED,
                   versions=dict(python=platform.python_version(), numpy=np.__version__,
                                 scipy=scipy.__version__, zlib=zlib.ZLIB_RUNTIME_VERSION),
                   assumptions=[
                       "Local simulation only. All rates divide by simulated airtime, excluding CPU and timeout waits.",
                       "Payload counts UTF-8 subject and body plus original attachment bytes once, before compression.",
                       "Network wire bytes include unbatched envelopes in both directions including receipts.",
                       "Transport bytes count modem inputs including batch framing and HF fragmentation, once per chunk.",
                       "HF uses Direct, variable combined bursts, compact link receipts, no L4 and modeled switching.",
                       "Wideband uses CP-OFDM, automatic modulation, zero CFO, no link ACKs or switching delay.",
                       "Network rates include the return exchange. Packet rates describe a single one-way IQ packet.",
                       "Each transfer restarts channel seed 42. These fixed cases do not estimate reliability.",
                       "kB/s uses 1000 bytes per second. Unverified rows have no reported rate.",
                   ], rows=rows)
    with (args.output / "network.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, allow_nan=False, indent=2)
        f.write("\n")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (args.output / "network.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return int(any(not r["verified"] for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
