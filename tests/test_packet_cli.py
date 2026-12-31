"""Offline direct packet CLI validation, delivery and airtime accounting."""

import json
from unittest.mock import MagicMock

import pytest

from hf_ai_modem import cli
from hf_ai_modem.arq.packet import HEADER_SECONDS, packet_capacity


def test_packet_mode_is_explicit_and_offline_only():
    parser = cli.build_parser()
    assert not parser.parse_args(["loopback"]).packet
    with pytest.raises(SystemExit):
        parser.parse_args(["daemon", "--call", "N0TEST", "--packet"])


@pytest.mark.parametrize(("options", "error"), [
    (["--fixed-mcs", "6"], "--no-l4"),
    (["--no-l4"], "--fixed-mcs"),
    (["--no-l4", "--fixed-mcs", "2"], "--fixed-mcs"),
    (["--no-l4", "--fixed-mcs", "11"], "--fixed-mcs"),
    (["--no-l4", "--fixed-mcs", "9", "--bw", "2700"], "--bw 2400"),
    (["--no-l4", "--fixed-mcs", "3", "--payload-bytes", str(5 * packet_capacity(3) + 1)], "five slots"),
])
def test_invalid_packet_never_starts_channel_or_codec(monkeypatch, capsys, options, error):
    monkeypatch.setattr(cli, "make_passband_channel_hub", MagicMock(side_effect=AssertionError))
    monkeypatch.setattr(cli, "load_default_l4_codec", MagicMock(side_effect=AssertionError))
    assert cli.main(["loopback", "--packet", "--json", *options]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["pass"] is False and error in report["error"]


def test_direct_mode_cannot_silently_drop_a_second_message():
    args = cli.build_parser().parse_args(["loopback", "--packet", "--no-l4", "--fixed-mcs", "6"])
    with pytest.raises(ValueError, match="one message"):
        cli.run_session(args, [b"one", b"two"])


@pytest.mark.parametrize(("sent", "acked", "delivery", "error"), [
    (False, False, [], "not acknowledged"),
    (True, False, [], "not acknowledged"),
    (True, True, [b"wrong"], "Received bytes"),
    (True, True, [b"From", b"From"], "Received bytes"),
])
def test_packet_requires_matching_receipt_and_exactly_one_delivery(monkeypatch, capsys, sent, acked, delivery, error):
    sender, receiver = MagicMock(), MagicMock()
    sender.send_packet.return_value = sent
    sender.metrics.packet_acked = acked
    sender.metrics.packet_attempts = 3
    receiver.recv_data.side_effect = delivery
    peers = [MagicMock(__enter__=MagicMock(return_value=p)) for p in (sender, receiver)]
    monkeypatch.setattr(cli, "FireballDaemon", MagicMock(side_effect=peers))
    assert cli.main([
        "loopback", "--packet", "--no-l4", "--fixed-mcs", "6", "--json", "--payload-bytes", "4"
    ]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["pass"] is False and error in result["error"]
    sender.send_packet.assert_called_once_with("N6DIV", b"From", mcs=6)
    sender.connect.assert_not_called()
    sender.disconnect.assert_not_called()


@pytest.mark.parametrize(("size", "slots"), [
    (packet_capacity(6), 1),
    (packet_capacity(6) + 1, 2),
    (5 * packet_capacity(6), 5),
])
def test_packet_passband_uses_minimum_slots(tmp_path, capsys, size, slots):
    payload = tmp_path / "binary.dat"
    payload.write_bytes((bytes(range(256)) * (size // 256 + 1))[:size])
    assert cli.main([
        "loopback", "--packet", "--no-l4", "--fixed-mcs", "6", "--snr", "20",
        "--burst", "4", "--json", "--payload-file", str(payload),
    ]) == 0
    row = json.loads(capsys.readouterr().out)
    assert row["pass"] and row["packet_mode"] and row["packet_acked"]
    assert row["fast_control"] and not row["use_l4"] and not row["disconnect_acked"]
    assert row["burst"] == slots
    assert row["app_bytes"] == row["wire_bytes"] == size
    assert row["mcs"] == [6]
    assert row["controls"] == row["rx_controls"] == row["packet_attempts"] == row["bursts"] == 1
    assert row["fast_controls"] == 2
    assert row["control_s"] == pytest.approx(HEADER_SECONDS + 0.300)
    assert row["turnaround_s"] == pytest.approx(0.550)
    assert row["seconds"] == pytest.approx(row["data_s"] + row["control_s"] + row["turnaround_s"])
    assert row["raw_bps"] == row["effective_bps"] == pytest.approx(8 * size / row["seconds"])


def test_damaged_receipt_still_costs_airtime(monkeypatch):
    from dataclasses import replace
    from hf_ai_modem.arq.packet_link import PacketLink

    send = PacketLink._send_receipt

    def bad_first(self, ack):
        if not self.station.metrics.packet_duplicates:
            ack = replace(ack, receipt_crc=ack.receipt_crc ^ 1)
        send(self, ack)

    monkeypatch.setattr(PacketLink, "_send_receipt", bad_first)
    args = cli.build_parser().parse_args(["loopback", "--packet", "--no-l4", "--snr", "20", "--fixed-mcs", "9"])
    row = cli.run_loopback(args, b"charge for both receipts")
    assert row["packet_attempts"] == row["packet_receipts_sent"] == 2
    assert row["packet_duplicates"] == 1
    assert row["control_s"] == pytest.approx(2 * (HEADER_SECONDS + 0.3))
    assert row["turnaround_s"] == pytest.approx(1.1)
    assert row["seconds"] == pytest.approx(row["control_s"] + row["turnaround_s"] + row["data_s"])
    assert row["raw_bps"] == pytest.approx(8 * row["wire_bytes"] / row["seconds"])


def test_rate_change_after_receipt_loss_keeps_one_delivery(monkeypatch):
    from hf_ai_modem.arq.packet_link import PacketLink

    send = PacketLink._send_receipt
    def drop_first(self, ack):
        if self.station.metrics.packet_duplicates:
            send(self, ack)

    monkeypatch.setattr(PacketLink, "_send_receipt", drop_first)
    args = cli.build_parser().parse_args([
        "loopback", "--packet", "--no-l4", "--snr", "20", "--fixed-mcs", "10", "--retry-mcs", "6",
    ])
    row = cli.run_loopback(args, bytes(938))
    assert row["pass"] and row["packet_acked"]
    assert row["mcs"] == [10, 6] and row["packet_slot_history"] == [1, 3]
    assert row["packet_attempts"] == 2 and row["packet_duplicates"] == 1
    assert row["packet_receipts_sent"] == 1
    assert row["data_s"] == pytest.approx(2 * 13/120 + 4 * .95)


@pytest.mark.parametrize("extra,size", [
    ([], 100), (["--packet", "--fixed-mcs", "6"], 100),
    (["--packet", "--fixed-mcs", "10"], 2101),
])
def test_retry_must_be_lower_and_fit_before_transmission(extra, size):
    args = cli.build_parser().parse_args(["loopback", "--no-l4", "--retry-mcs", "6", *extra])
    with pytest.raises(ValueError, match="retry"):
        cli.run_loopback(args, bytes(size))
