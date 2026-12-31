"""Accounting and failure handling for combined direct packet loopbacks."""

from dataclasses import replace
import json

import pytest

from hf_ai_modem import cli
from hf_ai_modem.arq import packet
from hf_ai_modem.arq.packet_link import PacketLink


DIRECT = ["loopback", "--packet", "--no-l4", "--fixed-mcs", "10", "--snr", "20", "--json"]
COMBINED = [*DIRECT, "--variable-burst", "--combined-burst"]
HEADER_GAIN = packet.HEADER_SECONDS - packet.COMBINED_HEADER_SECONDS


@pytest.mark.parametrize("extra", [[], ["--packet"], ["--variable-burst"]])
def test_combined_requires_both_direct_and_variable_modes(extra, capsys):
    assert cli.main(["loopback", "--combined-burst", "--json", *extra]) == 1
    report = json.loads(capsys.readouterr().out)
    assert not report["pass"] and "--packet and --variable-burst" in report["error"]


def test_combined_cannot_enable_live_radio():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["daemon", "--call", "N0TEST", "--combined-burst"])


@pytest.mark.parametrize(("size", "data_saved"), [(190, .75), (938, 0), (988, .75)])
def test_combined_saves_only_incremental_header_time(size, data_saved, capsys):
    def transfer(options):
        assert cli.main([*options, "--payload-bytes", str(size)]) == 0
        row = json.loads(capsys.readouterr().out)
        assert row["pass"] and row["packet_acked"] and row["variable_burst"]
        assert row["packet_attempts"] == row["rx_controls"] == row["packet_receipts_sent"] == 1
        assert row["packet_saved_s"] == pytest.approx(data_saved)
        assert row["turnaround_s"] == pytest.approx(.55)
        return row

    baseline = transfer([*DIRECT, "--variable-burst"])
    row = transfer(COMBINED)
    assert not baseline["combined_burst"] and baseline["packet_combined_attempts"] == 0
    assert baseline["packet_header_saved_s"] == 0
    assert row["combined_burst"] and row["packet_combined_attempts"] == 1
    assert row["controls"] == 0 and row["fast_controls"] == 1
    assert row["data_s"] == pytest.approx(baseline["data_s"])
    assert row["control_s"] == pytest.approx(packet.COMBINED_HEADER_SECONDS + .300)
    assert row["packet_header_saved_s"] == pytest.approx(HEADER_GAIN)
    assert baseline["seconds"] - row["seconds"] == pytest.approx(HEADER_GAIN)
    assert row["raw_bps"] == pytest.approx(size * 8 / row["seconds"])


def test_combined_fallback_charges_all_receipts_and_full_final_header(monkeypatch):
    send = PacketLink._send_receipt

    def damage_two_receipts(self, ack):
        if self.station.metrics.packet_duplicates < 2:
            ack = replace(ack, receipt_crc=ack.receipt_crc ^ 1)
        send(self, ack)

    monkeypatch.setattr(PacketLink, "_send_receipt", damage_two_receipts)
    args = cli.build_parser().parse_args([*COMBINED, "--retry-mcs", "6"])
    row = cli.run_loopback(args, bytes(190))
    assert row["packet_block_history"] == [4, 9, 19] and row["mcs"] == [10, 6, 6]
    assert row["packet_combined_attempts"] == row["packet_duplicates"] == 2
    assert row["controls"] == row["rx_controls"] == 1 and row["fast_controls"] == 2
    assert row["packet_receipts_sent"] == row["packet_attempts"] == 3
    assert row["packet_saved_s"] == pytest.approx(1.25)
    assert row["packet_header_saved_s"] == pytest.approx(2 * HEADER_GAIN)
    assert row["control_s"] == pytest.approx(2 * packet.COMBINED_HEADER_SECONDS + packet.HEADER_SECONDS + .9)
    assert row["turnaround_s"] == pytest.approx(3 * .55)
    assert row["seconds"] == pytest.approx(row["data_s"] + row["control_s"] + row["turnaround_s"])


@pytest.mark.parametrize(("field", "error"), [
    ("packet_combined_attempts", "combined packet attempt"),
    ("air_tx_data_s", "header airtime"),
    ("air_rx_s", "receipt accounting"),
])
def test_inconsistent_metrics_cannot_report_a_pass(monkeypatch, capsys, field, error):
    original = cli.FireballDaemon.send_packet

    def broken_metrics(self, *args, **kwargs):
        sent = original(self, *args, **kwargs)
        setattr(self.metrics, field, 0)
        return sent

    monkeypatch.setattr(cli.FireballDaemon, "send_packet", broken_metrics)
    assert cli.main([*COMBINED, "--payload-bytes", "190"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert not result["pass"] and error in result["error"]
