"""Compare aggregate previews with first-pass bytes on isolated stations."""

import base64
from contextlib import contextmanager
import json
import random

import pytest

from hf_ai_modem.network import airtime, batch, exchange, plan
from hf_ai_modem.network.store import Store


@pytest.fixture
def pair(tmp_path):
    return tuple(Store.at(tmp_path, call, clock=lambda: 1_900_000_000)
                 for call in ("ALPHA", "BRAVO"))


def _mail(a, dest, size=0, **fields):
    files = []
    if size:
        raw = random.Random(710).randbytes(size)
        files.append(dict(name="private.bin", data=base64.b64encode(raw).decode()))
    return a.queue(dict(kind="mail", to=dest, subject="Sensitive", body="Personal", files=files, **fields))


def test_policy_matches_station_budgets():
    assert plan.sync_options() == dict(limit=100, byte_limit=8388608)
    assert plan.sync_options("local", batch=False) == plan.sync_options()
    assert plan.sync_options("hf") == dict(limit=32, byte_limit=32768, packet_bytes=4935)
    assert plan.sync_options("hf", batch=False) == dict(limit=4, byte_limit=32768)
    assert plan.sync_options("wideband") == dict(limit=32, byte_limit=2097152, packet_bytes=65536)
    assert plan.sync_options("wideband", batch=False) == dict(limit=4, byte_limit=2097152)


@pytest.mark.parametrize("invalid", [
    dict(mode="other"), dict(batch=1), dict(mode="hf", turnaround_ms=-1),
    dict(mode="hf", snr_db=7), dict(mode="wideband", snr_db=5),
])
def test_invalid_link_settings(pair, invalid):
    with pytest.raises(ValueError):
        plan.preview(*pair, **invalid)


def test_read_only_including_expiry_subscriptions_and_receipts(pair, monkeypatch):
    a, b = pair
    with pytest.raises(ValueError):
        plan.preview(a, a)
    _mail(a, b.call, ttl_days=1)
    a.clock = b.clock = lambda: 1_900_086_400
    trash = _mail(a, b.call)
    a.flag([trash["id"]], {"trashed": True})
    _mail(a, "CHARLIE")
    _mail(b, a.call)
    exchange.receive(a, next(exchange.offers(b, a.call)).raw, b.call)
    _mail(b, a.call, 6000)
    _mail(a, b.call, 256)
    a.queue(dict(kind="dm", to=b.call, body="Direct conversation"))
    a.topic("private/channel", join=True)
    a.queue(dict(kind="post", topic="private/channel", body="Private channel"))
    b.topic("peer/only", join=True)
    shared = a.queue(dict(kind="post", topic="skywave/general", body="Community"))
    a.queue(dict(kind="reaction", topic="skywave/general", parent=shared["id"], body="OK"))

    # Even an ordinary snapshot can change an expired message's persisted status.
    transaction = Store.transaction

    @contextmanager
    def read_only(self, *, write=True):
        assert not write
        with transaction(self, write=False) as db:
            db.execute("PRAGMA query_only=ON")
            if self is b:
                def prohibit_mailbox(action, name, column, database, trigger):
                    return int(name == "messages")
                db.set_authorizer(prohibit_mailbox)
            yield db

    before = []
    for station in pair:
        with station.transaction(write=False) as db:
            before.append(list(db.iterdump()))
    with monkeypatch.context() as patch:
        patch.setattr(Store, "transaction", read_only)
        summary = plan.preview(a, b)
        assert summary == plan.preview(a, b)
    for station, original in zip(pair, before):
        with station.transaction(write=False) as db:
            assert list(db.iterdump()) == original
    assert summary["counts"] == dict(mail=1, dm=1, post=1, reaction=1, receipt=1)
    assert summary["topics"] == ["skywave/general"]
    assert summary["outgoing"] == summary["batches"] == 5
    assert summary["transport_bytes"] == summary["wire_bytes"]
    assert not summary["batch"] and not summary["more"] and not summary["chunks"]
    assert summary["seconds"] is summary["mcs"] is None
    for token in (a.call, b.call, "CHARLIE", shared["id"], "Sensitive", "Personal",
                  "private.bin", "private/channel", "peer/only", "Community", "Direct conversation"):
        assert token not in json.dumps(summary)


@pytest.mark.parametrize("mode,snr,grouped", [
    ("hf", 5, True), ("hf", 10, False), ("hf", 15, True), ("hf", 20, True),
    ("wideband", 30, True), ("wideband", 10, False),
])
def test_matches_first_pass_frames_and_costs(pair, mode, snr, grouped):
    a, b = pair
    for i in range(3):
        a.queue(dict(kind="dm", to=b.call, body=f"Report {i}"))
    _mail(a, b.call, 7500 if mode == "hf" else 70000)
    settings = dict(mode=mode, snr_db=snr, turnaround_ms=230, batch=grouped)
    expected = plan.preview(a, b, **settings)
    packets = []

    def transport(raw, source, peer):
        if source == a.call:
            packets.append(raw)
        return raw, {}

    run = batch.sync_batch if grouped else exchange.sync
    report = run(a, b, transport=transport, **plan.sync_options(**settings))
    assert not report["errors"] and report["receipts"] == 4
    assert expected["outgoing"] == report["sent"] == 4
    assert expected["batches"] == len(packets) == (2 if grouped else 4)
    assert expected["saved_bursts"] == 4 - len(packets)
    assert expected["wire_bytes"] == sum(len(r) for p in packets for r in batch.decode_batch(p))
    assert expected["packet_bytes"] == (airtime.packet_budget(snr) if mode == "hf" else 65536)
    if mode == "hf":
        estimates = [airtime.estimate(len(p), snr_db=snr, turnaround_ms=230) for p in packets]
        chunks = [e["chunks"] for e in estimates]
        assert expected["seconds"] == pytest.approx(sum(e["seconds"] for e in estimates))
        assert expected["mcs"] == estimates[0]["mcs"]
        assert expected["saved_seconds"] == pytest.approx(expected["standalone_seconds"] - expected["seconds"])
        assert (expected["saved_seconds"] > 0) == grouped
    else:
        chunks = [1 if len(p) <= 65536 else 2 for p in packets]
        assert expected["seconds"] is expected["standalone_seconds"] is expected["saved_seconds"] is None
    assert expected["chunks"] == sum(chunks)
    assert expected["transport_bytes"] == sum(len(p) + (n * 19 if n > 1 else 0) for p, n in zip(packets, chunks))
    assert not expected["more"]
    assert not plan.preview(a, b, **settings)["outgoing"]


def test_relay_refusal_stops_atomic_group_and_hop_zero_is_excluded(pair):
    a, b = pair
    a.configure(destination="THIRD", via=b.call)
    _mail(a, b.call)
    _mail(a, "THIRD", hop_limit=1)
    _mail(a, "THIRD", hop_limit=0)
    local = plan.preview(a, b)
    assert local["outgoing"] == 1 and local["relay_blocked"] and local["more"]
    hf = plan.preview(a, b, mode="hf")
    assert hf["outgoing"] == hf["wire_bytes"] == hf["seconds"] == 0
    assert hf["relay_blocked"] and hf["more"]
    b.configure(relay=True)
    accepted = plan.preview(a, b, mode="hf")
    assert accepted["transit"] == 1 and accepted["outgoing"] == 2
    assert not accepted["relay_blocked"] and not accepted["more"]


def test_limit_lookahead_is_not_counted(pair):
    a, b = pair
    for i in range(101):
        a.queue(dict(kind="dm", to=b.call, body=f"Message {i}"))
    for mode, grouped, limit in (("local", True, 100), ("hf", True, 32), ("wideband", False, 4)):
        result = plan.preview(a, b, mode=mode, batch=grouped)
        assert result["more"] and not result["oversize_bytes"]
        assert result["limit"] == result["outgoing"] == limit


def test_first_blocking_size_distinguishes_overflow_from_next_run(pair):
    a, b = pair
    _mail(a, b.call, 22000)
    _mail(a, b.call, 14000)
    result = plan.preview(a, b, mode="hf")
    assert result["more"] and result["outgoing"] == 1 and result["oversize_bytes"] == 0
    large = _mail(a, b.call, 40000, priority=2)
    result = plan.preview(a, b, mode="hf")
    assert result["more"] and result["outgoing"] == 0
    assert result["oversize_bytes"] == large["wire_bytes"]
    assert plan.preview(a, b, mode="wideband")["outgoing"] == 3


def test_wideband_envelope_overhead_carries_second_full_attachment_to_next_pass(pair):
    a, b = pair
    first = _mail(a, b.call, 1048576)
    _mail(a, b.call, 1048576)
    result = plan.preview(a, b, mode="wideband")
    assert result["more"] and result["outgoing"] == 1 and not result["oversize_bytes"]
    assert result["wire_bytes"] == first["wire_bytes"] > 1048576
    assert result["chunks"] == 17
    assert result["transport_bytes"] == result["wire_bytes"] + 17 * 19
