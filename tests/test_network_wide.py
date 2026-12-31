"""Local, deterministic wideband Network transfers. No radio or live profiles."""
import base64
from io import BytesIO
import json
import random
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hf_ai_modem import wideband
from hf_ai_modem.network import exchange, wide, wire
from hf_ai_modem.network.store import Store


@pytest.mark.parametrize("size", [
    1, wideband.MAX_PAYLOAD - 1, wideband.MAX_PAYLOAD, wideband.MAX_PAYLOAD + 1,
    2 * wide.PART_BYTES, 2 * wide.PART_BYTES + 1, wire.MAX_WIRE,
])
def test_frame_boundaries_and_out_of_order_reassembly(size):
    data = (b"FQ\x01" + random.Random(24).randbytes(size))[:size]
    packets = list(wide.fragments(data))
    if size <= wideband.MAX_PAYLOAD:
        assert packets == [data]
    else:
        assert 2 <= len(packets) <= 17
        assert all(len(p) == 65536 for p in packets[:-1])
        assert sum(map(len, packets)) == size + 19 * len(packets)
    assert wide.reassemble(reversed(packets), wire_bytes=size) == data


@pytest.mark.parametrize("size", [0, wire.MAX_WIRE + 1])
def test_invalid_sizes_fail_before_modulation(size):
    with pytest.raises(ValueError):
        wide.loopback(bytes(size), "TEST1", "TEST2")
    with pytest.raises(ValueError):
        wide.reassemble([], wire_bytes=size)


def test_reassembly_rejects_missing_mixed_corrupt_packets_and_forged_counts():
    size = 65537
    a, b = wide.fragments(bytes(size))
    _, other = wide.fragments(b"x" * size)
    for packets in (
        [], [a], [b], [a, a], [b, b], [a, b, a], [a, other],
        [a[:3], b], [a, b[:-1]], [a, b + b"x"], [a, b[:-1] + b"x"],
        [a + b"x", b], [b"bad" + a[3:], b], [a[:11] + b"\xff" * 8 + a[19:], b],
    ):
        with pytest.raises(ValueError):
            wide.reassemble(packets, wire_bytes=size)
    with pytest.raises(ValueError):
        wide.reassemble([b"xx"], wire_bytes=1)
    with pytest.raises(ValueError):
        wide.reassemble([b"xx", b"yy"], wire_bytes=2)


def test_single_packet_keeps_original_bytes_and_native_measurements():
    data = b"FQ\x01hello"
    args = dict(profile="25k", channel="multipath", snr_db=20, seed=22)
    out, stats = wide.loopback(data, "TEST1", "TEST2", **args)
    assert out == data
    assert stats["verified"] and stats["crc_ok"]
    assert stats["wire_bytes"] == stats["transport_bytes"] == len(data)
    assert stats["attempts"] == stats["chunks"] == 1
    assert stats["payload_bytes"] == len(data)
    assert stats["seconds"] == stats["samples"] / stats["sample_rate_hz"]


@pytest.mark.parametrize("invalid", [
    dict(seed=True), dict(seed=-1), dict(seed=2**32), dict(snr_db=float("nan")),
    dict(snr_db=-100), dict(profile="all"), dict(channel="unexpected"),
])
def test_invalid_settings(invalid):
    with pytest.raises(ValueError):
        wide.loopback(b"one", "TEST1", "TEST2", **invalid)


def test_one_damaged_packet_stops_transfer(monkeypatch):
    calls = []

    def damaged(packet, sender, peer, **kwargs):
        calls.append(kwargs["seed"])
        return (packet if len(calls) == 1 else packet[:-1]), dict(
            verified=True, crc_ok=True, wire_bytes=len(packet), mcs="16qam",
            sample_rate_hz=1280000, samples=1280, seconds=.001)

    monkeypatch.setattr(wideband, "loopback", damaged)
    with pytest.raises(RuntimeError, match="packet 2"):
        wide.loopback(bytes(150000), "TEST1", "TEST2", seed=2**32 - 1)
    assert calls == [2**32 - 1, 0]


def test_stdin_json_two_real_packets_and_size_check(monkeypatch, capsys):
    args = ["--stdin", "--json", "--sender=TEST1", "--peer=TEST2", "--profile", "1m",
            "--channel", "awgn", "--snr", "20"]
    data = random.Random(32).randbytes(65537)
    monkeypatch.setattr(wide.sys, "stdin", SimpleNamespace(buffer=BytesIO(data)))
    assert wide.main(args) == 0
    report = json.loads(capsys.readouterr().out)
    stats = report["stats"]
    assert base64.b64decode(report["received"], validate=True) == data
    assert stats["chunks"] == stats["attempts"] == 2
    assert stats["transport_bytes"] == len(data) + 38
    assert stats["wire_bytes"] == len(data) and stats["verified"] and stats["crc_ok"]
    monkeypatch.setattr(wide.sys, "stdin", SimpleNamespace(buffer=BytesIO(bytes(wire.MAX_WIRE + 5))))
    assert wide.main(args) == 2
    failed = json.loads(capsys.readouterr().out)
    assert "error" in failed and "received" not in failed


def test_full_mebibyte_mail_with_real_iq_and_return_receipt(tmp_path):
    """Reproduce WIDE_TRANSFERS.md with real modem work in both directions."""
    a, b = (Store.at(tmp_path, call, clock=lambda: 1800000000) for call in ("TEST1", "TEST2"))
    payload = random.Random(8021).randbytes(1 << 20)
    ident = "ab" * 16
    file = dict(name="sample.bin", data=base64.b64encode(payload).decode("ascii"))
    a.queue(dict(kind="mail", to=b.call, body="", files=[file]), ident=ident)
    legs = []

    def send(data, sender, peer):
        out, stats = wide.loopback(data, sender, peer, profile="2m", snr_db=20)
        assert out == data and stats["verified"] and stats["crc_ok"]
        assert stats["seconds"] == stats["samples"] / 2560000
        assert stats["raw_bps"] == pytest.approx(len(data) * 8 / stats["seconds"])
        legs.append(stats)
        return out, stats

    with patch.object(exchange, "new_id", return_value="cd" * 16):
        report = exchange.sync(a, b, transport=send)
    assert not report["errors"] and not report["more"]
    assert report["sent"] == report["receipts"] == 1
    assert report["chunks"] == report["attempts"] == 18
    assert [s["chunks"] for s in legs] == [17, 1]
    assert report["wire_bytes"] == sum(s["wire_bytes"] for s in legs)
    assert sum(s["transport_bytes"] for s in legs) == report["wire_bytes"] + 17 * 19
    assert report["seconds"] == pytest.approx(sum(s["seconds"] for s in legs))
    assert a.snapshot()["messages"][0]["status"] == "delivered"
    assert b.attachment(ident, 0).data == payload
