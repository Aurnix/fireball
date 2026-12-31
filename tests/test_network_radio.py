"""No radio hardware. Use a virtual 48 kHz cable and, for failure paths, a fake daemon."""

from collections import deque
from dataclasses import replace
import random
from types import SimpleNamespace

import pytest

from hf_ai_modem.arq.packet import packet_capacity
from hf_ai_modem.network import radio
from hf_ai_modem.network.wire import MAX_WIRE, Attachment, Envelope, decode, encode


MESSAGE = Envelope("ab" * 16, "mail", "W1AW", "K6PGV", 1760000000, 1760001000, body="Hello 🌍")


def test_in_memory_direct_packet_uses_combined_header_and_compact_receipt():
    data = encode(MESSAGE)
    received, stats = radio.loopback(data, "W1AW", "K6PGV", turnaround_ms=350)
    assert decode(received) == MESSAGE
    assert stats["verified"] and stats["wire_bytes"] == stats["transport_bytes"] == len(data)
    assert stats["chunks"] == stats["combined_attempts"] == stats["compact_acked"] == 1
    assert stats["mcs"] == 10 and stats["attempts"] == stats["receipts"] == 1
    assert stats["seconds"] == pytest.approx(5 / 12 + 0.15 + 0.35)
    assert stats["raw_bps"] == pytest.approx(len(data) * 8 / stats["seconds"])


def test_attachment_reassembled_across_two_real_passband_packets():
    file = Attachment("radio.bin", random.Random(169).randbytes(5012))
    message = replace(MESSAGE, files=(file,))
    data = encode(message)
    received, stats = radio.loopback(data, "W1AW", "K6PGV")
    assert received == data and decode(received) == message
    assert stats["chunks"] == stats["compact_acked"] == stats["receipts"] == 2
    assert stats["transport_bytes"] == len(data) + 2 * 19
    assert stats["seconds"] == pytest.approx(stats["tx_s"] + 2 * (0.15 + 0.55))


@pytest.mark.parametrize("mcs", range(3, 11))
def test_exact_packet_boundaries_and_escaped_bytes(mcs):
    capacity = 5 * packet_capacity(mcs)
    for data in (b"", b"FF\x01", b"FF\x01" + bytes(capacity), bytes(capacity), bytes(capacity + 1)):
        packets = list(radio.fragments(data, mcs))
        assert all(0 < len(p) <= capacity for p in packets)
        decoder = radio.Reassembler()
        recovered = [decoder.feed(p) for p in reversed(packets)]
        assert recovered == [None] * (len(packets) - 1) + [data]


def test_bounded_reassembly_with_interleaved_out_of_order_duplicates():
    data = random.Random(42).randbytes(12000)
    a = list(radio.fragments(data, 10))
    b = list(radio.fragments(data, 9))
    decoder = radio.Reassembler()
    assert decoder.feed(a[0]) is decoder.feed(a[0]) is None
    assert decoder.feed(b[-1]) is None
    assert decoder.feed(a[-1]) is None
    assert decoder.feed(a[1]) == data
    assert decoder.feed(b[0]) is None
    assert decoder.feed(b[1]) == data


def test_reject_incomplete_corrupted_and_inconsistent_parts():
    a, b = radio.fragments(bytes(5000), 10)
    decoder = radio.Reassembler()
    for invalid in (b"", b"FF\x01", a[:-1], b[:-1], a[:11] + b"\xff\xff" + a[13:]):
        with pytest.raises(ValueError):
            decoder.feed(invalid)
    assert decoder.feed(a) is None
    with pytest.raises(ValueError, match="duplicate"):
        decoder.feed(a[:-1] + b"x")
    with pytest.raises(ValueError, match="checksum"):
        decoder.feed(b[:-1] + b"x")
    with pytest.raises(ValueError):
        list(radio.fragments(bytes(MAX_WIRE + 1), 10))


def test_pending_memory_is_bounded_and_idle_transfers_expire(monkeypatch):
    now = 1.0
    monkeypatch.setattr(radio, "monotonic", lambda: now)
    decoder = radio.Reassembler()
    for index in range(8):
        assert decoder.feed(next(radio.fragments(bytes(5000 + index), 10))) is None
    extra = next(radio.fragments(bytes(6000), 10))
    with pytest.raises(ValueError, match="pending"):
        decoder.feed(extra)
    now += 301
    assert decoder.feed(extra) is None


class _Station:
    def __init__(self):
        self.messages = deque()
        self.cfg = SimpleNamespace(packet_retry_mcs=3)
        self.metrics = SimpleNamespace(
            packet_attempts=1, packet_combined_attempts=1, packet_compact_acked=True,
            total_air_s=2, air_tx_s=1.3, air_tx_data_s=1.2,
        )

    def send_packet(self, peer, payload, *, mcs, attempts):
        assert peer == "K6PGV" and mcs == 10 and attempts == 3
        assert len(payload) <= 5 * packet_capacity(3)
        self.messages.append(payload)
        return True

    def recv_data(self, timeout_s):
        return self.messages.popleft() if self.messages else None


def test_daemon_adapter_honors_retry_capacity_and_continues_after_timeout():
    station = _Station()
    data = bytes(range(256)) * 4
    stats = radio.send_wire(station, "k6pgv", data)
    assert stats["chunks"] == 2 and stats["seconds"] == 4
    decoder = radio.Reassembler()
    last = station.messages.pop()
    assert radio.recv_wire(station, timeout_s=0.1, reassembler=decoder) is None
    station.messages.append(last)
    assert radio.recv_wire(station, reassembler=decoder) == data


def test_unconfirmed_packet_stops_transfer():
    station = _Station()
    station.send_packet = lambda *args, **kwargs: False
    with pytest.raises(RuntimeError, match="not acknowledged"):
        radio.send_wire(station, "K6PGV", bytes(10000))
