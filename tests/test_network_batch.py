"""Bounded batch framing, transactional handoff and real software modem trials."""
import base64
from dataclasses import replace
import random
import struct
import zlib

import pytest

from hf_ai_modem.network import batch, exchange, wire
from hf_ai_modem.network.store import Store


def _msg(n=1, **fields):
    e = wire.Envelope(f"{n:032x}", "dm", "TEST1", "TEST2", 100, 300, body="Still here.")
    return wire.encode(replace(e, **fields))


def _frame(body, *, count=2, flag=0):
    raw = b"FBX\x01" + bytes((flag, count)) + body
    return raw + struct.pack("!I", zlib.crc32(raw))


def _item(raw):
    return struct.pack("!H", len(raw)) + raw


def test_codec_accepts_both_framings_and_mixed_origins_from_one_hop():
    x, y = _msg(), _msg(2, sender="TEST3", hops=("TEST1",))
    assert batch.encode_batch([x]) == x
    assert batch.decode_batch(x, sender="test1") == (x,)
    assert batch.decode_batch(_frame(_item(x) + _item(y)), sender="TEST1") == (x, y)
    raw = batch.encode_batch(iter([x, y]))
    assert raw[4] == 1 and len(raw) < len(x) + len(y)
    assert batch.decode_batch(raw, sender="TEST1") == (x, y)
    for data in (x, raw):
        with pytest.raises(ValueError, match="Sender"):
            batch.decode_batch(data, sender="TEST3")
    for other in (x, _msg(2, sender="TEST4"), y[:-1]):
        with pytest.raises(ValueError):
            batch.encode_batch([x, other])
        with pytest.raises(ValueError):
            batch.decode_batch(_frame(_item(x) + _item(other)))


def test_codec_limits():
    parts = tuple(_msg(i) for i in range(batch.MAX_ITEMS))
    assert batch.decode_batch(batch.encode_batch(parts)) == parts
    large = _msg(files=(wire.Attachment("log", random.Random(42).randbytes(70000)),))
    assert batch.decode_batch(batch.encode_batch([large])) == (large,)
    for group in ([], [None], [b""], [large, parts[0]], [*parts, _msg(99)]):
        with pytest.raises(ValueError):
            batch.encode_batch(group)


def test_malformed_frames_even_with_valid_outer_crc():
    body = _item(_msg()) + _item(_msg(2))
    compressed = zlib.compress(body)
    valid = _frame(body)
    for raw in (
        None, b"", b"FBX\x01", valid[:-1], valid + b"!", _frame(body + b"!"),
        _frame(body[:-1]), _frame(body, count=1), _frame(body, count=65),
        _frame(body, flag=3), _frame(b"\0\0" + body), _frame(b"\0"),
        _frame(b"x" * batch.MAX_BATCH_BYTES), _frame(body, flag=1),
        _frame(compressed[:-1], flag=1), _frame(compressed + compressed, flag=1),
        _frame(zlib.compress(b"x" * 1_000_000), flag=1),
    ):
        with pytest.raises(ValueError):
            batch.decode_batch(raw)


@pytest.fixture
def pair(tmp_path):
    return [Store.at(tmp_path, call, clock=lambda: 1800000000) for call in ("TEST1", "TEST2")]


def _queue(a, b, n=3):
    return [a.queue(dict(kind="dm", to=b.call, body=f"message {i}")) for i in range(n)]


@pytest.mark.parametrize("how", ["lost", "truncated", "substitution", "unverified"])
def test_failed_group_never_accepted_and_retries(pair, how):
    a, b = pair
    _queue(a, b)

    def transport(raw, *args):
        assert len(batch.decode_batch(raw)) == 3
        if how == "lost":
            raise TimeoutError("No receipt")
        if how == "truncated":
            return raw[:-1], {}
        if how == "substitution":
            return batch.encode_batch(reversed(batch.decode_batch(raw))), {}
        return raw, {"verified": False}

    report = batch.sync_batch(a, b, transport=transport)
    assert report["errors"] and report["more"] and not report["batches"]
    assert not b.snapshot()["messages"] and not b.snapshot()["receipts"]
    assert {m["status"] for m in a.snapshot()["messages"]} == {"failed"}
    assert batch.sync_batch(a, b)["receipts"] == 3
    assert not batch.sync_batch(a, b)["batches"]


def test_expiry_during_transport_rolls_back_every_message_and_receipt(pair):
    a, b = pair
    _queue(a, b, 1)
    a.queue(dict(kind="dm", to=b.call, ttl_days=1, body="Time sensitive"))

    def transport(raw, *args):
        b.clock = lambda now=a.now(): now + 86400
        return raw, {}

    assert "expired" in batch.sync_batch(a, b, transport=transport)["errors"][0]
    assert not b.snapshot()["messages"] and not b.snapshot()["receipts"]
    a.clock = b.clock
    report = batch.sync_batch(a, b)
    assert report["sent"] == report["receipts"] == 1


def test_lost_receipts_reissue_on_replay_without_duplicate_mail(pair):
    a, b = pair
    messages = _queue(a, b)

    def transport(raw, src, dst):
        if src == b.call:
            raise OSError("Lost packet")
        return raw, {}

    report = batch.sync_batch(a, b, transport=transport)
    assert report["sent"] == 3 and report["receipts"] == 0 and report["errors"]
    assert {m["status"] for m in a.snapshot()["messages"]} == {"forwarded"}
    for original in messages:
        a.retry(original["id"])
    report = batch.sync_batch(a, b)
    assert report["duplicates"] == report["receipts"] == 3
    assert len(b.snapshot()["messages"]) == 3
    assert {m["status"] for m in a.snapshot()["messages"]} == {"delivered"}


def test_relay_and_channel_scope(pair, tmp_path):
    a, b = pair
    c = Store.at(tmp_path, "TEST3", clock=a.clock)
    a.configure(destination=c.call, via=b.call)
    b.configure(relay=True)
    _queue(a, c)
    a.topic("local/quiet", join=True)
    for topic in ("skywave/general", "local/quiet"):
        a.queue(dict(kind="post", body="Radio check", topic=topic))
    report = batch.sync_batch(a, b)
    assert (report["relayed"], report["sent"], report["batches"]) == (3, 4, 1)
    assert [m["topic"] for m in b.snapshot()["messages"]] == ["skywave/general"]
    report = batch.sync_batch(b, c)
    assert report["sent"] == 4 and report["receipts"] == 3
    assert all(m["hops"] == [b.call] for m in c.snapshot()["messages"])
    assert batch.sync_batch(a, b)["receipts"] == 3
    assert all(m["status"] == "delivered" for m in a.snapshot()["messages"] if m["to"])
    assert not batch.sync_batch(a, b)["wire_bytes"]


def test_budget_priority_and_continuation(pair):
    a, b = pair
    _queue(a, b)
    urgent = a.queue(dict(kind="dm", to=b.call, body="Urgent", priority=2))
    report = batch.sync_batch(a, b, byte_limit=100)
    assert report["more"] and not report["errors"] and report["sent"] == 1
    assert b.snapshot()["messages"][0]["id"] == urgent["id"]
    assert batch.sync_batch(a, b, limit=1)["more"]
    assert batch.sync_batch(a, b)["sent"] == 2
    assert not batch.sync_batch(a, b)["more"]


def test_packet_budget_and_oversize_singletons(pair):
    a, b = pair
    _queue(a, b, 16)
    payload = random.Random(44).randbytes(4096)
    mail = a.queue(dict(kind="mail", to=b.call, files=[
        dict(name="image.bin", data=base64.b64encode(payload).decode())]))
    sizes = []

    def transport(raw, src, dst):
        group = batch.decode_batch(raw, sender=src)
        sizes.append(len(group))
        assert len(raw) <= 190 or (len(group) == 1 and raw == group[0])
        return raw, {}

    report = batch.sync_batch(a, b, transport=transport, byte_limit=2500, packet_bytes=190)
    assert report["more"] and report["errors"] and report["sent"] == 16
    assert max(sizes) > 1 and report["batches"] == len(sizes)
    assert batch.sync_batch(a, b, transport=transport, packet_bytes=190)["sent"] == 1
    assert b.attachment(mail["id"], 0).data == payload


def test_bidirectional_with_final_receipt_pass(pair):
    a, b = pair
    _queue(a, b)
    _queue(b, a, 5)
    report = batch.sync_batch(a, b)
    assert (report["sent"], report["received"], report["receipts"]) == (3, 5, 8)
    assert (report["batches"], report["saved_bursts"]) == (3, 13)
    for station in pair:
        messages = station.snapshot()["messages"]
        assert len(messages) == 8
        assert all(m["status"] == "delivered" for m in messages if m["sender"] == station.call)


def test_invalid_limits(pair):
    for kwargs in (dict(limit=True), dict(byte_limit=-1), dict(packet_bytes=0),
                   dict(packet_bytes=65537), dict(packet_bytes=True)):
        with pytest.raises(ValueError):
            batch.sync_batch(*pair, **kwargs)
    with pytest.raises(ValueError):
        batch.sync_batch(pair[0], pair[0])


@pytest.mark.parametrize("mode", ["direct", "wideband"])
def test_chat_airtime(tmp_path, monkeypatch, mode):
    """Compare both real software receivers using identical DM and receipt bytes."""
    if mode == "direct":
        from hf_ai_modem.network.radio import loopback
    else:
        from hf_ai_modem.wideband import loopback

    def run(fn):
        root = tmp_path / fn.__name__
        a, b = [Store.at(root, call, clock=lambda: 1800000000) for call in ("TEST1", "TEST2")]
        rng = random.Random(42)
        monkeypatch.setattr(exchange, "new_id", lambda: rng.randbytes(16).hex())
        for i in range(12):
            a.queue(dict(kind="dm", to=b.call, body=f"Check-in {i+1}, signal is clear."),
                    ident=exchange.new_id())
        result = fn(a, b, transport=loopback)
        assert result["sent"] == result["receipts"] == len(b.snapshot()["messages"]) == 12
        assert not result["errors"] and not result["more"]
        assert {m["status"] for m in a.snapshot()["messages"]} == {"delivered"}
        print(mode, fn.__name__, result)
        return result

    single, grouped = run(exchange.sync), run(batch.sync_batch)
    assert single["wire_bytes"] == grouped["wire_bytes"] == 2043
    assert grouped["transport_bytes"] < grouped["wire_bytes"]
    assert single["chunks"] == 24 and grouped["chunks"] == grouped["batches"] == 2
    assert grouped["saved_bursts"] == 22
    assert grouped["seconds"] < 0.25 * single["seconds"]
    if mode == "direct":
        assert grouped["standalone_seconds"] == pytest.approx(single["seconds"])
        assert grouped["saved_seconds"] == pytest.approx(single["seconds"] - grouped["seconds"])
    else:
        assert grouped["standalone_seconds"] is grouped["saved_seconds"] is None
