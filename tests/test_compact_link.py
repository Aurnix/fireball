"""Full, addressed exchanges and their radio-time budget, using passband audio."""

from dataclasses import replace
import json

import numpy as np
import pytest

from hf_ai_modem import cli
from hf_ai_modem.arq import ControlFrame, DaemonConfig, FireballDaemon, packet
from hf_ai_modem.arq.packet_link import PacketLink


DIRECT = "loopback --packet --no-l4 --fixed-mcs 10 --snr 20 --json".split()
COMBINED = [*DIRECT, "--variable-burst", "--combined-burst"]
COMPACT = [*COMBINED, "--compact-receipt"]


def run(options, size=190):
    args = cli.build_parser().parse_args(options)
    return cli.run_loopback(args, np.random.default_rng(42).bytes(size))


@pytest.mark.parametrize("mcs", range(3, 11))
def test_compact_request_flag_is_bound_to_the_packet(mcs):
    for blocks in (4, 19, 23, 94, 95):
        normal = packet.make_request("K6PGV", "N6DIV", 65535, mcs, (blocks + 18) // 19, blocks=blocks)
        small = packet.make_request("K6PGV", "N6DIV", 65535, mcs, (blocks + 18) // 19,
                                    blocks=blocks, compact_receipt=True)
        assert ControlFrame.unpack(small.pack()) == small
        assert small.pack()[14] == normal.pack()[14] | 128
        assert packet.parse_request(normal) == packet.parse_request(small)
        assert packet.request_blocks(small) == blocks
        assert packet.wants_compact_receipt(small) and not packet.wants_compact_receipt(normal)
        assert packet.make_receipt(small, b"test") != packet.make_receipt(normal, b"test")
        with pytest.raises(ValueError, match="combined"):
            packet.encode_packet(small, b"test")


@pytest.mark.parametrize("ms", [0, 350, 433, 434, 550, 5000])
def test_modeled_turnaround_boundary_and_receipt_cost(ms):
    row = run([*COMPACT, "--turnaround-ms", str(ms)])
    assert row["packet_compact_acked"] and row["packet_compact_receipts"] == 1
    assert row["turnaround_ms"] == ms
    assert row["turnaround_s"] == pytest.approx(ms / 1000)
    assert row["packet_receipt_saved_s"] == pytest.approx(.15)
    assert row["rx_controls"] == 1 and row["fast_controls"] == row["controls"] == 0
    assert row["seconds"] == pytest.approx(5 / 12 + .15 + ms / 1000)
    assert (row["seconds"] < 1) == (ms <= 433)
    assert row["raw_bps"] == pytest.approx(1520 / row["seconds"])


def test_default_budget_and_standard_receipt_still_available():
    full, short = run(COMBINED), run(COMPACT)
    assert full["turnaround_ms"] == short["turnaround_ms"] == 550
    assert full["seconds"] - short["seconds"] == pytest.approx(.15)
    assert full["data_s"] == short["data_s"]
    assert not full["packet_compact_acked"] and full["packet_compact_receipts"] == 0
    assert run([*DIRECT, "--turnaround-ms", "410"])["turnaround_s"] == pytest.approx(.41)


@pytest.mark.parametrize("options", [
    [*DIRECT, "--compact-receipt"], [*COMPACT, "--turnaround-ms", "-1"],
    [*COMPACT, "--turnaround-ms", "5001"], ["loopback", "--json", "--turnaround-ms", "350"],
])
def test_invalid_options_rejected_before_transmission(options, capsys):
    assert cli.main(options) == 1
    assert not json.loads(capsys.readouterr().out)["pass"]


def test_compact_requires_combined_on_sender():
    with pytest.raises(ValueError, match="combined_burst"):
        FireballDaemon(cli.make_passband_channel_hub(20).station_a, config=DaemonConfig(compact_receipt=True))


def test_wrong_compact_token_and_wrong_checksum_require_regular_fallback(monkeypatch):
    send = PacketLink._send_receipt

    def damaged(self, ack, *, compact=False):
        if compact:
            if self.station.metrics.packet_duplicates:
                ack = replace(ack, receipt_crc=ack.receipt_crc ^ 1)
            else:
                ack = replace(ack, seq=ack.seq ^ 1)
        send(self, ack, compact=compact)

    monkeypatch.setattr(PacketLink, "_send_receipt", damaged)
    row = run([*COMPACT, "--retry-mcs", "6", "--turnaround-ms", "350"])
    assert row["packet_block_history"] == [4, 9, 19]
    assert row["packet_compact_receipts"] == row["packet_duplicates"] == 2
    assert row["packet_receipts_sent"] == 3 and not row["packet_compact_acked"]
    assert row["control_s"] == pytest.approx(2 * 13 / 120 + .38 + 2 * .15 + .3)
    assert row["turnaround_s"] == pytest.approx(3 * .35)
    assert row["packet_receipt_saved_s"] == pytest.approx(.30)
    assert row["fast_controls"] == 2


def test_missing_reply_is_not_billed_as_a_transmission(monkeypatch):
    send = PacketLink._send_receipt

    def skip_first(self, ack, *, compact=False):
        if self.station.metrics.packet_duplicates:
            send(self, ack, compact=compact)

    monkeypatch.setattr(PacketLink, "_send_receipt", skip_first)
    row = run([*COMPACT, "--turnaround-ms", "350"])
    assert row["packet_attempts"] == 2
    assert row["packet_compact_receipts"] == row["packet_receipts_sent"] == 1
    assert row["control_s"] == pytest.approx(2 * 13 / 120 + .15)
    assert row["turnaround_s"] == pytest.approx(3 * .175)
