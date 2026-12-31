"""Isolated software-only TNC exchanges. Never contact an existing TNC or audio device."""

import base64
import json
import random
from time import monotonic

import pytest

from hf_ai_modem.network import tnc
from hf_ai_modem.network.store import Store, stations


@pytest.fixture
def pair(tmp_path):
    return Store.at(tmp_path, "K6PGV"), Store.at(tmp_path, "N6DIV")


def test_offline_default_and_explicit_live_gate(pair, tmp_path, monkeypatch, capsys):
    a, b = pair
    a.queue(dict(kind="mail", to=b.call, body="Pending"))
    a.queue(dict(kind="post", topic="skywave/general", body="For the channel"))
    before = a.snapshot()["messages"]

    def forbidden(*args, **kwargs):
        pytest.fail("Preview or unconfirmed live request opened a socket")

    monkeypatch.setattr(tnc.socket, "create_connection", forbidden)
    args = ["--root", str(tmp_path), "--station", a.call, "--peer", b.call]
    assert tnc.main(args) == 0
    assert json.loads(capsys.readouterr().out)["eligible_first_64"] == 1
    assert tnc.main(args + ["--topic", "skywave/general"]) == 0
    assert json.loads(capsys.readouterr().out)["eligible_first_64"] == 2
    for bad in (["--call"], ["--answer"], ["--allow-live"], ["--topic", "not/joined"],
                ["--rounds", "0"], ["--max-bytes", "50000"], ["--timeout", "99999"]):
        assert tnc.main(args + bad) == 1
        assert json.loads(capsys.readouterr().out)["error"]
    with pytest.raises(ValueError, match="authorization"):
        tnc.session(a, b.call, caller=True)
    assert stations(tmp_path) == [a.call, b.call]
    assert a.snapshot()["messages"] == before


def test_two_connected_daemons_exchange_private_and_selected_channel_traffic(pair):
    a, b = pair
    a.queue(dict(kind="mail", to=b.call, body="Hello from the first station"))
    b.queue(dict(kind="dm", to=a.call, body="Hello from the second station"))
    b.queue(dict(kind="post", topic="skywave/general", body="Site report"))
    result = tnc.simulate(a, b, options=tnc.Options(topics=("skywave/general",), timeout_s=45))
    caller, answer = result["caller"], result["responder"]
    assert caller["quiet"] and answer["quiet"]
    assert caller["received"] == 2 and answer["received"] == 1
    assert caller["receipts"] == answer["receipts"] == 1
    assert caller["sent_bytes"] == answer["received_bytes"]
    assert answer["sent_bytes"] == caller["received_bytes"]
    assert result["seconds"] > 0 and result["data_bursts"] >= 6
    for station in pair:
        messages = station.snapshot()["messages"]
        assert len(messages) == 3
        assert any(m["status"] == "delivered" for m in messages)


def test_resume_after_one_bounded_round_across_reopened_stores(pair):
    a, b = pair
    raw = random.Random(42).randbytes(1600)
    file = {"name": "mail.dat", "data": base64.b64encode(raw).decode()}
    queued = a.queue(dict(kind="mail", to=b.call, body="", files=[file]))
    first = tnc.simulate(a, b, options=tnc.Options(rounds=1, max_bytes=1024, timeout_s=45))
    assert not first["caller"]["quiet"]
    assert 0 < first["responder"]["partial_bytes"] < len(raw)
    assert b.snapshot()["messages"] == []
    assert a.snapshot()["messages"][0]["status"] == "queued"
    a, b = Store(a.path, a.call), Store(b.path, b.call)
    second = tnc.simulate(a, b, options=tnc.Options(max_bytes=1024, timeout_s=45))
    assert second["caller"]["receipts"] == 1
    assert second["responder"]["partial_bytes"] == 0
    assert b.attachment(queued["id"], 0).data == raw
    assert a.snapshot()["messages"][0]["status"] == "delivered"


def test_cli_simulation_does_not_change_real_queues(pair, tmp_path, capsys):
    a, b = pair
    a.queue(dict(kind="dm", to=b.call, body="Simulation only"))
    assert tnc.main(["--root", str(tmp_path), "--station", a.call, "--peer", b.call,
                     "--simulate", "--timeout", "45"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["mode"] == "simulation" and report["caller"]["receipts"] == 1
    assert a.snapshot()["messages"][0]["status"] == "queued"
    assert b.snapshot()["messages"] == []


class _Bytes:
    """Partial reads and coalesced frames without any external sockets."""

    def __init__(self):
        self.buffer = bytearray()

    def settimeout(self, seconds):
        assert seconds > 0

    def recv(self, count):
        take = min(count, 7)
        data = self.buffer[:take]
        del self.buffer[:take]
        return bytes(data)

    def sendall(self, data):
        self.buffer.extend(data)


class _Command(_Bytes):
    def __init__(self, local, peer):
        super().__init__()
        self.status = dict(callsign=local, peer=peer, state="CONNECTED", session_id=29, packet_mode=False)

    def sendall(self, data):
        assert data == b"STATUS\r\n"
        reply = "PTT OFF\r\nSTATUS " + json.dumps(self.status) + "\r\n"
        self.buffer.extend(reply.encode("ascii"))


def _links():
    data = _Bytes()
    a, b = "K6PGV", "N6DIV"
    deadline = monotonic() + 5
    tx = tnc._Link(_Command(a, b), data, a, b, deadline)
    rx = tnc._Link(_Command(b, a), data, b, a, deadline)
    tx.sid = rx.sid = 29
    tx.nonce = rx.nonce = b"abcdefgh"
    return tx, rx


def test_framing_survives_tcp_fragmentation_and_coalescing():
    tx, rx = _links()
    tx.send(tnc._OFFER, 1, b"a" * 1024)
    tx.send(tnc._OFFER, 2, b"b")
    assert rx.read(tnc._OFFER, 1, 1024) == b"a" * 1024
    assert rx.read(tnc._OFFER, 2, 1024) == b"b"
    assert rx.received == tx.sent


@pytest.mark.parametrize("field,value", [
    ("peer", "W1AW"), ("callsign", "W1AW"), ("session_id", 30),
    ("packet_mode", True), ("state", "IDLE"),
])
def test_changed_status_blocks_both_directions(field, value):
    tx, rx = _links()
    tx.send(tnc._OFFER, 1, b"test")
    rx.command.status[field] = value
    with pytest.raises(RuntimeError):
        rx.read(tnc._OFFER, 1, 100)
    with pytest.raises(RuntimeError):
        rx.send(tnc._REPLY, 1, b"reply")
    assert rx.sent == 0


@pytest.mark.parametrize("fault", ["short", "crc", "size", "nonce", "turn", "magic", "timeout"])
def test_bad_frame_fails_closed(fault):
    tx, rx = _links()
    tx.send(tnc._OFFER, 1, b"test")
    if fault == "short":
        del rx.data.buffer[-1]
    if fault == "crc":
        rx.data.buffer[-1] ^= 1
    if fault == "nonce":
        rx.nonce = b"12345678"
    if fault == "magic":
        rx.data.buffer[0] ^= 1
    if fault == "timeout":
        rx.deadline = monotonic() - 1
    with pytest.raises((ValueError, ConnectionError, TimeoutError)):
        rx.read(tnc._OFFER, 2 if fault == "turn" else 1, 3 if fault == "size" else 100)
