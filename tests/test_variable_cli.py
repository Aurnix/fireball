"""Verify packet block reports against actual 48 kHz loopback waveforms."""

import json

import pytest

from hf_ai_modem import cli
from hf_ai_modem.arq.packet_link import PacketLink
from hf_ai_modem.arq.session import SessionMetrics


DIRECT = ["loopback", "--packet", "--no-l4", "--snr", "20", "--fixed-mcs", "10"]


def test_variable_is_only_available_for_direct_loopback(capsys):
    assert cli.main(["loopback", "--variable-burst", "--json"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert not result["pass"] and "--packet" in result["error"]
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["daemon", "--call", "N0TEST", "--variable-burst"])


@pytest.mark.parametrize(("size", "slots", "blocks"), [
    (190, 1, 4),
    (938, 1, 19),
    (988, 2, 23),
    (4935, 5, 95),
])
def test_packet_data_airtime_matches_reported_blocks(capsys, size, slots, blocks):
    def transfer(*flags):
        assert cli.main([*DIRECT, "--json", "--payload-bytes", str(size), *flags]) == 0
        row = json.loads(capsys.readouterr().out)
        assert row["pass"] and row["packet_acked"]
        assert row["packet_full_blocks"] == 19 * slots
        assert row["packet_attempts"] == 1 and row["burst"] == slots
        return row

    full = transfer()
    short = transfer("--variable-burst")
    assert not full["variable_burst"] and short["variable_burst"]
    assert full["packet_block_history"] == [slots * 19] and not full["packet_saved_s"]
    assert short["packet_block_history"] == [blocks]
    assert short["packet_saved_s"] == pytest.approx((19 * slots - blocks) * .05)
    assert short["data_s"] == pytest.approx(13 / 120 + blocks * .05)
    assert full["seconds"] - short["seconds"] == pytest.approx(short["packet_saved_s"])


def test_final_full_retry_counts_all_attempts_once(monkeypatch):
    # Lose the first two receipts. The receiver must re-ack the same bytes
    # at a different MCS and then with full slots, delivering only one copy.
    send = PacketLink._send_receipt

    def third_only(self, receipt):
        if self.station.metrics.packet_duplicates == 2:
            send(self, receipt)

    monkeypatch.setattr(PacketLink, "_send_receipt", third_only)
    args = cli.build_parser().parse_args([*DIRECT, "--variable-burst", "--retry-mcs", "6"])
    row = cli.run_loopback(args, bytes(190))
    assert row["packet_attempts"] == 3 and row["packet_duplicates"] == 2
    assert row["packet_receipts_sent"] == 1
    assert row["mcs"] == [10, 6, 6] and row["packet_slot_history"] == [1, 1, 1]
    assert row["packet_block_history"] == [4, 9, 19]
    assert row["packet_full_blocks"] == 57 and row["packet_saved_s"] == pytest.approx(1.25)
    assert row["data_s"] == pytest.approx(3 * 13 / 120 + 32 * .05)
    assert row["raw_bps"] == pytest.approx(190 * 8 / row["seconds"])


@pytest.mark.parametrize(("history", "slots"), [([], 1), ([0], 1), ([4], 6), ([96], 1)])
def test_invalid_packet_counters_do_not_claim_savings(history, slots):
    args = cli.build_parser().parse_args([*DIRECT, "--variable-burst"])
    metrics = SessionMetrics(
        tx_wire_bytes=190, packet_attempts=1, mcs_history=[10], packet_block_history=history,
        tx_control_bursts=1, tx_data_bursts=1, tx_subframes_sent=slots, tx_subframes_acked=1,
    )
    with pytest.raises(RuntimeError, match="Inconsistent packet"):
        cli._packet_block_report(args, metrics)
