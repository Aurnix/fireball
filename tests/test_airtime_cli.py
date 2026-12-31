"""Software loopback contract for Skywave and the paired throughput benchmark."""

import json
from unittest.mock import MagicMock

import pytest

from hf_ai_modem import cli


def test_fast_control_is_explicit_for_each_entry_point():
    parser = cli.build_parser()
    for command in (["loopback"], ["daemon", "--call", "N0TEST"]):
        assert not parser.parse_args(command).fast_control
        assert parser.parse_args([*command, "--fast-control"]).fast_control


def test_loopback_missing_codec_never_reports_an_l4_trial(monkeypatch, capsys):
    monkeypatch.setattr(cli, "load_default_l4_codec", lambda: None)
    assert cli.main(["loopback", "--json", "--payload-bytes", "32", "--burst", "1", "--snr", "20"]) == 0
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert report["pass"] and report["disconnect_acked"] and not report["use_l4"]
    assert report["wire_bytes"] == report["app_bytes"] == 32
    assert "Sending raw bytes" in captured.err


def test_loopback_rejects_empty_input(tmp_path, capsys):
    empty = tmp_path / "empty.bin"
    empty.touch()
    assert cli.main(["loopback", "--no-l4", "--json", "--payload-file", str(empty)]) == 1
    assert json.loads(capsys.readouterr().out)["pass"] is False


@pytest.mark.parametrize(("ack", "received"), [(False, b"From"), (True, b"bad!")])
def test_forced_or_corrupt_transfer_does_not_pass(monkeypatch, capsys, ack, received):
    sender = MagicMock()
    sender.metrics.disconnect_acked = ack
    sender.disconnect.return_value = True  # also true on a forced idle transition
    receiver = MagicMock()
    receiver.recv_data.return_value = received
    peers = [MagicMock(__enter__=MagicMock(return_value=p)) for p in (sender, receiver)]
    monkeypatch.setattr(cli, "FireballDaemon", MagicMock(side_effect=peers))
    assert cli.main(["loopback", "--payload-bytes", "4", "--no-l4", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["pass"] is False
    sender.disconnect.assert_called_once()


def test_verified_passband_json_and_legacy_report(tmp_path, capsys):
    payload = tmp_path / "sample.bin"
    payload.write_bytes(bytes(range(128)))
    args = ["loopback", "--snr", "20", "--no-l4", "--burst", "1", "--payload-file", str(payload)]
    assert cli.main(args + ["--fast-control", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["pass"] is True
    assert report["fast_control"] is True and report["fast_controls"] > 0
    assert report["use_l4"] is False
    assert report["snr_db"] == 20 and report["channel"] == "awgn"
    assert report["bw_hz"] == 2400 and report["burst"] == 1
    assert report["wire_bytes"] == report["app_bytes"] == 128
    assert report["controls"] > 0 and report["rx_controls"] > 0
    assert report["mcs"] and report["bursts"] > 0
    assert report["seconds"] == pytest.approx(report["data_s"] + report["control_s"] + report["turnaround_s"])
    assert report["effective_bps"] == report["raw_bps"] == pytest.approx(128 * 8 / report["seconds"])
    assert cli.main(args) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 4
    assert lines[0].startswith("Loopback PASS | AWGN SNR=+20.0 dB")
    assert lines[1].startswith("  Payload: 128 B app -> 128 B wire")
    assert "Simulated on-air session time" in lines[2]
    assert lines[3].endswith(" bps EFFECTIVE (L4)")


def test_train_keeps_message_boundaries_in_one_data_burst():
    args = cli.build_parser().parse_args(["loopback", "--snr", "20", "--burst", "5", "--fast-control", "--no-l4"])
    packets = [bytes([i]) * (i + 12) for i in range(5)]
    result = cli.run_session(args, packets)
    assert result["pass"] and result["bursts"] == 1
    assert result["app_bytes"] == result["wire_bytes"] == sum(map(len, packets))


def test_train_detects_duplicate_delivery(monkeypatch):
    sender = MagicMock()
    receiver = MagicMock()
    receiver.recv_data.side_effect = [b"a", b"b", b"b"]
    peers = [MagicMock(__enter__=MagicMock(return_value=p)) for p in (sender, receiver)]
    monkeypatch.setattr(cli, "FireballDaemon", MagicMock(side_effect=peers))
    args = cli.build_parser().parse_args(["loopback", "--no-l4"])
    with pytest.raises(RuntimeError, match="Received bytes"):
        cli.run_session(args, [b"a", b"b"])


def test_train_rejects_empty_packet_before_startup():
    args = cli.build_parser().parse_args(["loopback", "--no-l4"])
    with pytest.raises(ValueError, match="empty"):
        cli.run_session(args, [b"a", b""])
