"""Bounded JSON benchmark and binary stdin bridge, including real Network receipt routing."""

import base64
from io import BytesIO
import json
import random
import sys
from types import SimpleNamespace
import zlib

import pytest

from hf_ai_modem.network.exchange import sync
from hf_ai_modem.network.store import Store
from hf_ai_modem.wideband import MAX_PAYLOAD, loopback
from hf_ai_modem.wideband.__main__ import main


def test_repeatable_json_file_and_range(tmp_path, capsys):
    path = tmp_path / "binary.dat"
    data = bytes(range(256))
    path.write_bytes(data)
    args = ["--json", "--file", str(path), "--profile", "25k,2m", "--snr", "10:30:10"]
    assert main(args) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["schema"] == "fireball.wideband.v1"
    assert len(first["rows"]) == 6 and all(row["verified"] for row in first["rows"])
    assert first["payload_crc32"] == f"{zlib.crc32(data):08x}"
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out) == first


@pytest.mark.parametrize("args", [
    ["--snr", "nan"], ["--snr", "0:30:0"], ["--snr", "-10:30:1"],
    ["--payload-bytes", "0"], ["--payload-bytes", str(MAX_PAYLOAD + 1)],
    ["--profile", "bad"], ["--profile", "25k", "--cfo-hz", "16000"],
    ["--seed", "-1"], ["--stdin", "--snr", "10,20"],
])
def test_bounded_errors_are_json(args, capsys):
    assert main(["--json", *args]) == 2
    error = json.loads(capsys.readouterr().out)
    assert error["error"] and not error["rows"] and "received" not in error


@pytest.mark.parametrize("length", [1, 672, MAX_PAYLOAD])
def test_binary_stdin_returns_verified_recovered_bytes(length, monkeypatch, capsys):
    data = random.Random(56).randbytes(length)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=BytesIO(data)))
    assert main(["--stdin", "--json", "--profile", "1m", "--snr", "20"]) == 0
    trial = json.loads(capsys.readouterr().out)
    assert base64.b64decode(trial["received"], validate=True) == data
    stats = trial["stats"]
    assert stats["verified"] and stats["attempts"] == stats["chunks"] == 1
    assert stats["wire_bytes"] == len(data) and stats["seconds"] > 0


def test_failed_stdin_never_echoes_input(monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=BytesIO(b"should not echo")))
    assert main(["--stdin", "--snr", "-20"]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["error"] and "received" not in result


def test_wideband_network_mail_and_destination_receipt(tmp_path):
    sender = Store.at(tmp_path, "N6DIV")
    recipient = Store.at(tmp_path, "K6PGV")
    payload = random.Random(8).randbytes(48000)
    queued = sender.queue({
        "to": recipient.call, "kind": "mail", "subject": "Map", "body": "Trail notes",
        "files": [{"name": "map.bin", "data": base64.b64encode(payload).decode()}],
    })
    result = sync(sender, recipient, transport=loopback)
    assert result["errors"] == []
    assert result["sent"] == result["receipts"] == 1
    assert result["attempts"] == result["chunks"] == 2
    assert result["wire_bytes"] > len(payload)
    assert result["seconds"] > 0
    assert recipient.attachment(queued["id"], 0).data == payload
    assert sender.snapshot()["messages"][0]["status"] == "delivered"
